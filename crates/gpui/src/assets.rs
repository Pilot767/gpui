#[cfg(test)]
mod failed_image_tests;
#[cfg(feature = "image")]
mod gif_decoder;
mod image;
#[cfg(feature = "image")]
mod image_adapter;
mod image_cache;
mod image_loader;
mod image_source;

pub use image::Image;
pub use image_cache::{
    AnyImageCache, ImageCache, ImageCacheItem, ImageCacheProvider, RetainAllImageCache,
    RetainAllImageCacheProvider, retain_all,
};
pub use image_loader::{ImageAssetLoader, ImageCacheError, ImgResourceLoader};
pub use image_source::ImageSource;

use crate::{DevicePixels, ImageFormat, ParsedSvg, Pixels, Result, SharedString, Size, size};
use smallvec::SmallVec;

use std::{
    borrow::Cow,
    fmt,
    hash::Hash,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

/// Allocation limits a decoder must enforce before allocating pixel buffers.
#[derive(Clone, Copy, Debug)]
pub struct ImageDecodeLimits {
    /// Maximum bytes for either the decoder output or the BGRA copy of a still image.
    pub max_image_bytes: u64,
    /// Maximum bytes per animation frame, since all frames are retained.
    pub max_frame_bytes: u64,
}

impl Default for ImageDecodeLimits {
    fn default() -> Self {
        Self {
            max_image_bytes: 512 * 1024 * 1024,
            max_frame_bytes: 128 * 1024 * 1024,
        }
    }
}

/// Decodes raster images on the asset loader's background task.
pub trait ImageDecoder: Send + Sync + 'static {
    /// Use the supplied format for clipboard images and detect it for other resources.
    /// Return `Ok(None)` for unrecognized bytes so GPUI can try SVG. Return an error
    /// for recognized but invalid data. Enforce `limits` before allocating frames.
    fn decode(
        &self,
        bytes: &[u8],
        format: Option<&ImageFormat>,
        limits: ImageDecodeLimits,
    ) -> Result<Option<RenderImage>>;

    /// Declared raster formats this decoder accepts, most preferred first.
    /// This does not restrict which encoded images the clipboard can carry.
    fn formats(&self) -> &[ImageFormat] {
        &[]
    }

    /// Raster extensions without leading dots, excluding SVG.
    fn extensions(&self) -> &'static [&'static str] {
        &[]
    }
}

/// GPUI's built-in decoder. Without the `image` feature it recognizes no raster formats.
pub struct DefaultImageDecoder;

#[cfg(not(feature = "image"))]
impl ImageDecoder for DefaultImageDecoder {
    fn decode(
        &self,
        _: &[u8],
        _: Option<&ImageFormat>,
        _: ImageDecodeLimits,
    ) -> Result<Option<RenderImage>> {
        Ok(None)
    }
}

/// A source of assets for this app to use.
pub trait AssetSource: 'static + Send + Sync {
    /// Load the given asset from the source path.
    fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>>;

    /// List the assets at the given path.
    fn list(&self, path: &str) -> Result<Vec<SharedString>>;
}

impl AssetSource for () {
    fn load(&self, _path: &str) -> Result<Option<Cow<'static, [u8]>>> {
        Ok(None)
    }

    fn list(&self, _path: &str) -> Result<Vec<SharedString>> {
        Ok(vec![])
    }
}

/// A unique identifier for the image cache
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct ImageId(pub usize);

impl ImageId {
    pub(crate) fn next() -> Self {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
        Self(NEXT_ID.fetch_add(1, Ordering::SeqCst))
    }
}

#[derive(PartialEq, Eq, Hash, Clone, Copy)]
#[expect(missing_docs)]
pub struct RenderImageParams {
    pub image_id: ImageId,
    pub frame_index: usize,
}

/// Tightly packed BGRA8 pixels in top-to-bottom row order. The alpha is straight, except in an image made with
/// [`Self::keep_premultiplied`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BgraImage {
    size: Size<DevicePixels>,
    /// Shared with the atlases that draw from them. Nothing changes the pixels while they are.
    pixels: Arc<Vec<u8>>,
    premultiplied: bool,
}

impl BgraImage {
    /// Dimensions in device pixels.
    pub fn size(&self) -> Size<DevicePixels> {
        self.size
    }

    /// Tightly packed BGRA8 pixels in row-major order.
    pub fn as_bytes(&self) -> &[u8] {
        &self.pixels
    }

    /// Returns the pixels as `[blue, green, red, alpha]` arrays in row-major order.
    pub fn pixels(&self) -> &[[u8; 4]] {
        self.pixels.as_chunks().0
    }

    /// Returns the backing BGRA8 buffer, without copying unless a clone or a texture shares it.
    pub fn into_bytes(self) -> Vec<u8> {
        Arc::unwrap_or_clone(self.pixels)
    }

    /// Whether the colors are already multiplied by their alpha.
    pub fn is_premultiplied(&self) -> bool {
        self.premultiplied
    }

    /// Takes ownership of premultiplied BGRA8 pixels and leaves them premultiplied, which is how windows draw them.
    /// Painting such an image converts nothing, so it suits frames that are shown once, such as those of an animation.
    pub fn keep_premultiplied(width: u32, height: u32, pixels: Vec<u8>) -> Result<Self> {
        let image = Self::from_bgra(width, height, pixels)?;
        Ok(Self {
            premultiplied: true,
            ..image
        })
    }

    /// Converts the premultiplied BGRA8 output of a transparent render target in place.
    pub fn from_premultiplied_bgra(width: u32, height: u32, pixels: Vec<u8>) -> Result<Self> {
        use std::sync::OnceLock;

        let mut image = Self::from_bgra(width, height, pixels)?;
        static CHANNELS: [OnceLock<[u8; 256]>; 256] = [const { OnceLock::new() }; 256];
        let pixels = Arc::make_mut(&mut image.pixels);
        let (blocks, tail) = pixels.as_chunks_mut::<4>().0.as_chunks_mut::<16>();
        for block in blocks {
            let alpha = block[0][3];
            let uniform = block.iter().fold(true, |same, p| same & (p[3] == alpha));
            if uniform && matches!(alpha, 0 | 255) {
                continue;
            }
            for [channels @ .., alpha] in block {
                let row = CHANNELS[*alpha as usize].get_or_init(|| {
                    std::array::from_fn(|value| {
                        let mut pixel = [value as u8, 0, 0, *alpha];
                        crate::color::unpremultiply(&mut pixel);
                        pixel[0]
                    })
                });
                for channel in channels {
                    *channel = row[*channel as usize];
                }
            }
        }
        for pixel in tail {
            crate::color::unpremultiply(pixel);
        }
        Ok(image)
    }

    /// Takes ownership of exactly `width * height * 4` bytes without copying.
    pub fn from_bgra(width: u32, height: u32, pixels: Vec<u8>) -> Result<Self> {
        anyhow::ensure!(
            width > 0
                && height > 0
                && (u64::from(width) * u64::from(height)).checked_mul(4)
                    == Some(pixels.len() as u64),
            "invalid BGRA buffer for {width}x{height} frame"
        );
        Ok(Self {
            size: size(
                DevicePixels(width.try_into()?),
                DevicePixels(height.try_into()?),
            ),
            pixels: Arc::new(pixels),
            premultiplied: false,
        })
    }
}

/// One full image and its playback duration.
#[derive(Clone, Debug)]
pub struct ImageFrame {
    /// The frame's pixels.
    pub image: BgraImage,
    /// Time to display this frame.
    pub delay: Duration,
}

impl ImageFrame {
    /// Takes ownership of a tightly packed BGRA8 frame.
    pub fn from_bgra(width: u32, height: u32, pixels: Vec<u8>, delay: Duration) -> Result<Self> {
        Ok(Self {
            image: BgraImage::from_bgra(width, height, pixels)?,
            delay,
        })
    }

    /// Dimensions in device pixels.
    pub fn size(&self) -> Size<DevicePixels> {
        self.image.size()
    }

    /// Tightly packed BGRA8 pixels in row-major order.
    pub fn as_bytes(&self) -> &[u8] {
        self.image.as_bytes()
    }
}

pub(crate) enum ImageLayoutSize {
    RasterScale(f32),
    Logical(Size<Pixels>),
}

/// A cached and processed image, in BGRA format
pub struct RenderImage {
    /// The ID associated with this image
    pub id: ImageId,
    pub(crate) layout_size: ImageLayoutSize,
    /// The parsed SVG this image was rasterized from, if any, so it can be
    /// rasterized again at the size it is painted at.
    pub(crate) svg: Option<Arc<ParsedSvg>>,
    /// Число возвратов к первому кадру после первого показа. None означает показ без ограничения.
    pub(crate) repeat_count: Option<u32>,
    data: ImageData,
}

enum ImageData {
    Frames(SmallVec<[ImageFrame; 1]>),
    /// The bitmap of a vector image. Painting rasterizes the document at the painted
    /// size instead, so most images never need this one.
    Svg {
        document: Arc<ParsedSvg>,
        raster_scale: f32,
        size: Size<DevicePixels>,
        frame: OnceLock<ImageFrame>,
    },
}

impl PartialEq for RenderImage {
    fn eq(&self, other: &Self) -> bool {
        let Self {
            id,
            layout_size: _,
            svg: _,
            repeat_count: _,
            data: _,
        } = self;
        *id == other.id
    }
}

impl Eq for RenderImage {}

static IMAGE_DROPS: AtomicUsize = AtomicUsize::new(0);

impl Drop for RenderImage {
    fn drop(&mut self) {
        // A window on the foreground thread must also notice images dropped by workers.
        IMAGE_DROPS.fetch_add(1, Ordering::Release);
    }
}

impl RenderImage {
    pub(crate) fn drop_generation() -> usize {
        IMAGE_DROPS.load(Ordering::Acquire)
    }

    /// Create a still image or animation in playback order.
    pub fn from_frames(data: impl IntoIterator<Item = ImageFrame>) -> Self {
        Self::from_frame_data(data.into_iter().collect(), None)
    }

    fn from_frame_data(data: SmallVec<[ImageFrame; 1]>, repeat_count: Option<u32>) -> Self {
        Self {
            id: ImageId::next(),
            layout_size: ImageLayoutSize::RasterScale(1.0),
            svg: None,
            repeat_count,
            data: ImageData::Frames(data),
        }
    }

    /// Creates an image whose bitmap of `size` is rasterized when it is first read.
    pub(crate) fn from_svg(
        document: Arc<ParsedSvg>,
        raster_scale: f32,
        size: Size<DevicePixels>,
        layout_size: ImageLayoutSize,
    ) -> Self {
        Self {
            id: ImageId::next(),
            layout_size,
            svg: Some(document.clone()),
            repeat_count: None,
            data: ImageData::Svg {
                document,
                raster_scale,
                size,
                frame: OnceLock::new(),
            },
        }
    }

    #[cfg(test)]
    pub(crate) fn for_test(frame_count: usize, width: u32, height: u32) -> Self {
        let pixels = vec![0; (width * height * 4) as usize];
        let frame = ImageFrame::from_bgra(width, height, pixels, Duration::ZERO).unwrap();
        Self::from_frames(std::iter::repeat_n(frame, frame_count))
    }

    /// Convert this image into a byte slice.
    ///
    /// The bitmap of a vector SVG is rasterized by the first call.
    pub fn as_bytes(&self, frame_index: usize) -> Option<&[u8]> {
        match &self.data {
            ImageData::Frames(frames) => frames.get(frame_index).map(ImageFrame::as_bytes),
            ImageData::Svg {
                document,
                raster_scale,
                size: _,
                frame,
            } => (frame_index == 0).then(|| {
                frame
                    .get_or_init(|| document.rasterize_scaled(*raster_scale))
                    .as_bytes()
            }),
        }
    }

    /// Whether [`Self::as_bytes`] returns colors that are already multiplied by their alpha.
    pub fn is_premultiplied(&self, frame_index: usize) -> bool {
        match &self.data {
            ImageData::Frames(frames) => frames
                .get(frame_index)
                .is_some_and(|frame| frame.image.premultiplied),
            ImageData::Svg { .. } => false,
        }
    }

    /// The pixels of a frame, which an atlas may be able to draw from without a copy.
    pub(crate) fn shared_pixels(&self, frame_index: usize) -> Option<&Arc<Vec<u8>>> {
        match &self.data {
            ImageData::Frames(frames) => Some(&frames.get(frame_index)?.image.pixels),
            ImageData::Svg { .. } => None,
        }
    }

    fn frame_size(&self, frame_index: usize) -> Option<Size<DevicePixels>> {
        match &self.data {
            ImageData::Frames(frames) => frames.get(frame_index).map(ImageFrame::size),
            ImageData::Svg { size, .. } => (frame_index == 0).then_some(*size),
        }
    }

    /// Get the size of this image, in pixels.
    pub fn size(&self, frame_index: usize) -> Size<DevicePixels> {
        self.frame_size(frame_index).unwrap_or_default()
    }

    /// Get the logical size of the frame for display.
    pub(crate) fn render_size(&self, frame_index: usize) -> Size<Pixels> {
        let Some(size) = self.frame_size(frame_index) else {
            return Size::default();
        };
        match self.layout_size {
            ImageLayoutSize::RasterScale(scale_factor) => {
                size.map(|v| (v.0 as f32 / scale_factor).into())
            }
            ImageLayoutSize::Logical(size) => size,
        }
    }

    /// Get the delay of this frame from the previous
    pub fn frame_duration(&self, frame_index: usize) -> Duration {
        let delay = match &self.data {
            ImageData::Frames(frames) => frames.get(frame_index).map(|frame| frame.delay),
            ImageData::Svg { .. } => (frame_index == 0).then_some(Duration::ZERO),
        };
        delay.unwrap_or(Duration::from_millis(100))
    }

    /// Get the number of frames for this image.
    pub fn frame_count(&self) -> usize {
        match &self.data {
            ImageData::Frames(frames) => frames.len(),
            ImageData::Svg { .. } => 1,
        }
    }
}

impl fmt::Debug for RenderImage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ImageData")
            .field("id", &self.id)
            .field("size", &self.frame_size(0))
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Context as _;

    #[test]
    fn transparent_readback_matches_each_channel_at_every_alpha() {
        let mut pixels: Vec<u8> = (0..=255u8)
            .flat_map(|alpha| (0..=255u8).flat_map(move |c| [c, !c, c.rotate_left(3), alpha]))
            .collect();
        let image = BgraImage::from_premultiplied_bgra(256, 256, pixels.clone()).unwrap();
        for pixel in pixels.chunks_exact_mut(4) {
            crate::color::unpremultiply(pixel);
        }
        assert_eq!(image.as_bytes(), pixels);
    }

    #[test]
    fn transparent_readback_preserves_bgra_order_and_reuses_the_buffer() {
        let pixels = vec![16, 32, 85, 85, 0, 0, 0, 0, 1, 2, 3, 255];
        let ptr = pixels.as_ptr();
        let image = BgraImage::from_premultiplied_bgra(3, 1, pixels).unwrap();
        assert_eq!(image.pixels(), &[[48, 96, 255, 85], [0; 4], [1, 2, 3, 255]]);
        let pixels = image.into_bytes();
        assert_eq!(pixels.as_ptr(), ptr);
    }

    #[test]
    fn unpremultiplying_rounds_to_the_nearest_channel_value() {
        let image = BgraImage::from_premultiplied_bgra(2, 1, vec![1, 1, 1, 1, 2, 0, 7, 7]).unwrap();
        assert_eq!(image.pixels(), &[[255, 255, 255, 1], [73, 0, 255, 7]]);
    }

    #[test]
    fn taking_the_pixels_of_a_frame_leaves_the_shared_ones() -> Result<()> {
        let image = BgraImage::from_bgra(512, 512, vec![7; 512 * 512 * 4])?;
        let render_image = RenderImage::from_frames([ImageFrame {
            image: image.clone(),
            delay: Duration::ZERO,
        }]);
        assert!(render_image.shared_pixels(1).is_none());
        let shared = render_image.shared_pixels(0).context("not shared")?.clone();
        assert_eq!(
            shared.as_ptr(),
            render_image.as_bytes(0).context("no frame")?.as_ptr()
        );

        let mut taken = image.into_bytes();
        taken.fill(9);
        assert!(shared.iter().all(|byte| *byte == 7));
        Ok(())
    }

    #[test]
    fn frames_require_exactly_four_bytes_per_pixel() {
        for (width, height, len) in [(0, 1, 0), (1, 1, 3), (1, 1, 5), (u32::MAX, u32::MAX, 4)] {
            assert!(ImageFrame::from_bgra(width, height, vec![0; len], Duration::ZERO).is_err());
        }
    }

    #[test]
    fn empty_render_image_does_not_panic() {
        let image = RenderImage::from_frames([]);
        assert_eq!(image.frame_count(), 0);
        assert_eq!(image.size(0), Size::default());
        assert_eq!(image.as_bytes(0), None);
        assert_eq!(image.render_size(0), Size::default());
        assert_eq!(image.frame_duration(0), Duration::from_millis(100));
        let _ = format!("{image:?}");
    }

    #[test]
    fn raster_image_layout_uses_each_frames_size() -> Result<()> {
        let image = RenderImage::from_frames([
            ImageFrame::from_bgra(2, 1, vec![0; 8], Duration::ZERO)?,
            ImageFrame::from_bgra(1, 3, vec![0; 12], Duration::ZERO)?,
        ]);
        assert_eq!(image.render_size(0), size(crate::px(2.), crate::px(1.)));
        assert_eq!(image.render_size(1), size(crate::px(1.), crate::px(3.)));
        assert_eq!(image.render_size(2), Size::default());
        Ok(())
    }
}
