use super::image_adapter::{
    MAX_CONSECUTIVE_FRAME_ERRORS, animation_delay, check_decoded_bytes, rgba_bytes,
};
use crate::{ImageFrame, RenderImage};
use anyhow::{Context as _, Result};
use gif::{ColorOutput, DecodeOptions, Decoder, DisposalMethod, Repeat};
use smallvec::SmallVec;
use std::{io::Cursor, time::Duration};

/// Decodes every frame as it is shown, drawn over what the earlier ones left.
///
/// `image` visits the whole canvas for each frame, pixel by pixel. This draws the area of the
/// frame straight from palette indices to BGRA and copies the rest.
pub(super) fn decode_gif_image(bytes: &[u8], max_frame_bytes: u64) -> Result<RenderImage> {
    let mut options = DecodeOptions::new();
    options.set_color_output(ColorOutput::Indexed);
    let mut decoder = options
        .read_info(Cursor::new(bytes))
        .context("reading GIF")?;
    let (width, height) = (decoder.width().into(), decoder.height().into());
    check_decoded_bytes(width, height, rgba_bytes(width, height), max_frame_bytes)?;
    let repeat_count = match decoder.repeat() {
        Repeat::Finite(0) | Repeat::Infinite => None,
        Repeat::Finite(count) => Some(count.into()),
    };
    let mut canvas = Canvas {
        width: width as usize,
        pixels: vec![[0; 4]; width as usize * height as usize],
    };
    let mut indices = Vec::new();
    let mut frames = SmallVec::new();
    let mut consecutive_errors = 0;

    while consecutive_errors < MAX_CONSECUTIVE_FRAME_ERRORS {
        let area = match decoder.next_frame_info() {
            Ok(Some(frame)) => Area::of(frame),
            Ok(None) => break,
            Err(error) => {
                log::debug!("Skipping GIF frame due to decode error: {error}");
                consecutive_errors += 1;
                continue;
            }
        };
        // A frame can be larger than the canvas.
        let (frame_width, frame_height) = (area.width as u32, area.height as u32);
        let frame_bytes = rgba_bytes(frame_width, frame_height);
        check_decoded_bytes(frame_width, frame_height, frame_bytes, max_frame_bytes)?;
        let colors = colors(&decoder, area.transparent);
        indices.clear();
        indices.resize(area.width * area.height, 0);
        if let Err(error) = decoder.read_into_buffer(&mut indices) {
            log::debug!("Skipping GIF frame due to decode error: {error}");
            consecutive_errors += 1;
            continue;
        }
        consecutive_errors = 0;
        let pixels = canvas.show(&area, &indices, &colors);
        frames.push(ImageFrame::from_bgra(width, height, pixels, area.delay)?);
    }

    if frames.is_empty() {
        anyhow::bail!("GIF could not be decoded: all frames failed");
    }
    Ok(RenderImage::from_frame_data(frames, repeat_count))
}

/// The palette in BGRA. An index that is transparent or not in the palette has an alpha of 0.
fn colors(decoder: &Decoder<Cursor<&[u8]>>, transparent: Option<u8>) -> [[u8; 4]; 256] {
    let mut colors = [[0; 4]; 256];
    let palette = decoder.palette().unwrap_or_default();
    for (color, &[red, green, blue]) in colors.iter_mut().zip(palette.as_chunks::<3>().0) {
        *color = [blue, green, red, 255];
    }
    if let Some(index) = transparent {
        colors[usize::from(index)] = [0; 4];
    }
    colors
}

/// Where a frame is drawn, and what is left of it for the next one.
struct Area {
    left: usize,
    top: usize,
    width: usize,
    height: usize,
    transparent: Option<u8>,
    disposal: DisposalMethod,
    delay: Duration,
}

impl Area {
    fn of(frame: &gif::Frame) -> Self {
        Self {
            left: frame.left.into(),
            top: frame.top.into(),
            width: frame.width.into(),
            height: frame.height.into(),
            transparent: frame.transparent,
            disposal: frame.dispose,
            delay: animation_delay(Duration::from_millis(u64::from(frame.delay) * 10)),
        }
    }

    /// The part of each row of the canvas that the frame covers.
    fn rows<'a>(
        &self,
        pixels: &'a mut [[u8; 4]],
        canvas_width: usize,
    ) -> impl Iterator<Item = &'a mut [[u8; 4]]> {
        let left = self.left.min(canvas_width);
        let right = (self.left + self.width).min(canvas_width);
        pixels
            .chunks_exact_mut(canvas_width.max(1))
            .skip(self.top)
            .take(self.height)
            .map(move |row| &mut row[left..right])
    }
}

struct Canvas {
    width: usize,
    pixels: Vec<[u8; 4]>,
}

impl Canvas {
    fn show(&mut self, area: &Area, indices: &[u8], colors: &[[u8; 4]; 256]) -> Vec<u8> {
        let draw = |pixels: &mut [[u8; 4]]| {
            let indices = indices.chunks_exact(area.width.max(1));
            for (row, indices) in area.rows(pixels, self.width).zip(indices) {
                for (pixel, &index) in row.iter_mut().zip(indices) {
                    let color = colors[usize::from(index)];
                    if color[3] != 0 {
                        *pixel = color;
                    }
                }
            }
        };
        let shown = match area.disposal {
            DisposalMethod::Any | DisposalMethod::Keep => {
                draw(&mut self.pixels);
                self.pixels.clone()
            }
            DisposalMethod::Background | DisposalMethod::Previous => {
                let mut shown = self.pixels.clone();
                draw(&mut shown);
                shown
            }
        };
        if area.disposal == DisposalMethod::Background {
            for row in area.rows(&mut self.pixels, self.width) {
                row.fill([0; 4]);
            }
        }
        shown.into_flattened()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gif::{Encoder, Frame};
    use image::{AnimationDecoder as _, codecs::gif::GifDecoder};
    use std::borrow::Cow;

    const PALETTE: [u8; 12] = [9, 8, 7, 200, 0, 0, 0, 200, 0, 0, 0, 200];

    fn encode(size: (u16, u16), palette: &[u8], frames: &[Frame]) -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut encoder = Encoder::new(&mut bytes, size.0, size.1, palette).unwrap();
        for frame in frames {
            encoder.write_frame(frame).unwrap();
        }
        drop(encoder);
        bytes
    }

    fn frame(area: (u16, u16, u16, u16), dispose: DisposalMethod) -> Frame<'static> {
        let (left, top, width, height) = area;
        let indices = 0..u32::from(width) * u32::from(height);
        Frame {
            left,
            top,
            width,
            height,
            dispose,
            delay: 4,
            transparent: Some(0),
            buffer: indices
                .map(|index| (index * 7 / 3 % 5) as u8)
                .collect::<Vec<_>>()
                .into(),
            ..Frame::default()
        }
    }

    /// What `image` makes of the frames that it can read.
    fn expected(bytes: &[u8]) -> Vec<(Vec<u8>, Duration)> {
        let frames = GifDecoder::new(Cursor::new(bytes)).unwrap().into_frames();
        let frames = frames.take(MAX_CONSECUTIVE_FRAME_ERRORS).flatten();
        frames
            .map(|frame| {
                let delay = animation_delay(frame.delay().into());
                (frame.into_buffer().into_raw_bgra(), delay)
            })
            .collect()
    }

    fn decoded(bytes: &[u8]) -> Vec<(Vec<u8>, Duration)> {
        let image = decode_gif_image(bytes, u64::MAX).unwrap();
        (0..image.frame_count())
            .map(|index| {
                let pixels = image.as_bytes(index).unwrap().to_vec();
                (pixels, image.frame_duration(index))
            })
            .collect()
    }

    #[test]
    fn frames_have_the_pixels_of_the_image_crate() {
        use DisposalMethod::{Any, Background, Keep, Previous};

        let areas = [
            (0, 0, 9, 7),
            (2, 1, 4, 3),
            (6, 5, 5, 4),
            (9, 0, 3, 3),
            (0, 7, 3, 3),
            (0, 0, 12, 10),
        ];
        let frames = [Any, Keep, Background, Previous]
            .into_iter()
            .flat_map(|dispose| areas.map(|area| frame(area, dispose)))
            .enumerate()
            .map(|(index, mut frame)| {
                frame.delay = index as u16 % 3;
                frame.interlaced = index % 2 == 1;
                if index % 4 == 3 {
                    frame.transparent = None;
                    frame.palette = Some(vec![50, 60, 70, 80, 90, 100]);
                }
                frame
            })
            .collect::<Vec<_>>();
        let orders: [fn(usize) -> usize; 3] =
            [|index| index, |index| 23 - index, |index| index * 7 % 24];
        for order in orders {
            let frames = (0..24).map(|index| frames[order(index)].clone());
            let bytes = encode((9, 7), &PALETTE, &frames.collect::<Vec<_>>());
            let expected = expected(&bytes);
            assert_eq!(expected.len(), 24);
            assert!(decoded(&bytes) == expected);
        }
    }

    #[test]
    fn an_animation_repeats_as_often_as_it_says() {
        for (repeat, expected) in [
            (None, None),
            (Some(Repeat::Finite(0)), None),
            (Some(Repeat::Infinite), None),
            (Some(Repeat::Finite(3)), Some(3)),
        ] {
            let mut bytes = Vec::new();
            let mut encoder = Encoder::new(&mut bytes, 2, 2, &PALETTE).unwrap();
            if let Some(repeat) = repeat {
                encoder.set_repeat(repeat).unwrap();
            }
            encoder
                .write_frame(&frame((0, 0, 2, 2), DisposalMethod::Keep))
                .unwrap();
            drop(encoder);
            let image = decode_gif_image(&bytes, u64::MAX).unwrap();
            assert_eq!(image.repeat_count, expected, "{repeat:?}");
        }
    }

    #[test]
    fn a_damaged_frame_is_left_out() {
        let mut first = frame((0, 0, 9, 7), DisposalMethod::Keep);
        first.buffer = Cow::from(vec![1; 63]);
        let last = frame((1, 1, 5, 5), DisposalMethod::Keep);
        let whole = encode((9, 7), &PALETTE, &[first.clone(), last.clone()]);
        let size = whole.len() - encode((9, 7), &PALETTE, &[first]).len();
        for removed in 2..size {
            let cut = &whole[..whole.len() - removed];
            assert!(decoded(cut) == expected(cut), "without {removed} bytes");
        }
        assert_eq!(decoded(&whole).len(), 2);
        assert_eq!(decoded(&whole[..whole.len() - 8]).len(), 1);
    }

    #[test]
    fn a_frame_larger_than_the_canvas_is_limited() {
        let bytes = encode(
            (2, 2),
            &PALETTE,
            &[frame((0, 0, 3, 3), DisposalMethod::Keep)],
        );
        assert_eq!(decode_gif_image(&bytes, 36).unwrap().frame_count(), 1);
        let error = decode_gif_image(&bytes, 35).unwrap_err().to_string();
        assert!(error.contains("exceeds the limit"), "{error}");
    }
}
