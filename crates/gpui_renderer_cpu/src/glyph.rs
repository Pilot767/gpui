//! Glyphs and other sprites that only have a coverage and are drawn in one color.

use std::ops::Range;

use crate::DamageRegion;
use gpui::{
    Bounds, ContentMask, GlyphCorrection, Hsla, MonochromeSprite, ScaledPixels, SubpixelSprite,
    TransformationMatrix,
};

use crate::{
    Canvas,
    atlas::Tiles,
    blend::{self, Channels, Color},
    cache::Cache,
    renderer::covered,
    sample::{BLOCK, Position, Scaler, Texel, Tile},
};

/// Draws glyphs, and remembers how to correct them for the latest colors.
pub(crate) struct Glyphs {
    correction: GlyphCorrection,
    inks: Cache<Ink, 5, 64>,
    /// Memory for sprites that don't show their tile as it is.
    coverage: Vec<u8>,
    subpixel_coverage: Vec<u32>,
    blocks: Vec<Block>,
}

/// Neighboring pixels that a glyph covers at least in part.
struct Block {
    /// How far it is from the first pixel of the glyph.
    offset: usize,
    weights: [Channels; BLOCK],
}

/// How many texels of a glyph are looked up before their pixels are blended. The weights of so
/// many stay in the fastest cache.
const TEXELS: usize = 1024;

/// A text color with the weight that every coverage gives it, for each channel of a pixel.
struct Ink {
    channels: [Channels; 4],
    /// Three tables for the channels of subpixel glyphs, otherwise one for all of them.
    weights: Vec<[Channels; 256]>,
}

impl Default for Glyphs {
    fn default() -> Self {
        Self {
            correction: GlyphCorrection::from_env(),
            inks: Cache::default(),
            coverage: Vec::new(),
            subpixel_coverage: Vec::new(),
            blocks: Vec::new(),
        }
    }
}

impl Glyphs {
    pub(crate) fn draw_monochrome(
        &mut self,
        sprite: &MonochromeSprite,
        tiles: Tiles<'_>,
        canvas: &mut Canvas<'_>,
        region: DamageRegion,
    ) {
        if !reaches(&sprite.bounds, &sprite.transformation, region) {
            return;
        }
        let Some(tile) = tiles.monochrome(&sprite.tile) else {
            return;
        };
        let mut buffer = std::mem::take(&mut self.coverage);
        if let Some((area, tile)) = place(
            tile,
            &sprite.bounds,
            &sprite.content_mask,
            &sprite.transformation,
            region,
            &mut buffer,
        ) {
            let ink = ink(&mut self.inks, sprite.color, false, &self.correction);
            let stride = canvas.stride();
            let pixels = canvas.pixels_from(area.left, area.top);
            with_whole_blocks(pixels, stride, &tile, |pixels| {
                ink.blend_monochrome(pixels, stride, tile, &mut self.blocks);
            });
        }
        self.coverage = buffer;
    }

    pub(crate) fn draw_subpixel(
        &mut self,
        sprite: &SubpixelSprite,
        is_bgr: bool,
        tiles: Tiles<'_>,
        canvas: &mut Canvas<'_>,
        region: DamageRegion,
    ) {
        if !reaches(&sprite.bounds, &sprite.transformation, region) {
            return;
        }
        let Some(tile) = tiles.subpixel(&sprite.tile) else {
            return;
        };
        let mut buffer = std::mem::take(&mut self.subpixel_coverage);
        if let Some((area, tile)) = place(
            tile,
            &sprite.bounds,
            &sprite.content_mask,
            &sprite.transformation,
            region,
            &mut buffer,
        ) {
            let ink = ink(&mut self.inks, sprite.color, true, &self.correction);
            let stride = canvas.stride();
            let pixels = canvas.pixels_from(area.left, area.top);
            with_whole_blocks(pixels, stride, &tile, |pixels| {
                ink.blend_subpixel(pixels, stride, tile, is_bgr, &mut self.blocks);
            });
        }
        self.subpixel_coverage = buffer;
    }
}

fn ink<'a>(
    inks: &'a mut Cache<Ink, 5, 64>,
    color: Hsla,
    is_subpixel: bool,
    correction: &GlyphCorrection,
) -> &'a Ink {
    let Hsla { h, s, l, a } = color;
    let [h, s, l, a] = [h, s, l, a].map(f32::to_bits);
    inks.get([u32::from(is_subpixel), h, s, l, a], || {
        Ink::new(blend::color(color), is_subpixel, correction)
    })
}

impl Ink {
    /// Follows `apply_contrast_and_gamma_correction` in the shaders of `gpui_renderer_wgpu`.
    fn new(color: Color, is_subpixel: bool, correction: &GlyphCorrection) -> Self {
        let [b, g, r, alpha] = color;
        let brightness = 0.30 * r + 0.59 * g + 0.11 * b;
        let contrast = if is_subpixel {
            correction.subpixel_enhanced_contrast
        } else {
            correction.grayscale_enhanced_contrast
        } * (4.0 * (0.75 - brightness)).clamp(0.0, 1.0);
        let weights = |brightness: f32| {
            let [x, y, z, w] = correction.gamma_ratios;
            std::array::from_fn(|coverage| {
                let coverage = coverage as f32 / 255.0;
                let contrasted = coverage * (contrast + 1.0) / (coverage * contrast + 1.0);
                let gamma = (x * brightness + y) * contrasted + (z * brightness + w);
                let corrected = contrasted + contrasted * (1.0 - contrasted) * gamma;
                [blend::weight(corrected.clamp(0.0, 1.0) * alpha); 4]
            })
        };
        Self {
            channels: [blend::channels(color); 4],
            weights: if is_subpixel {
                vec![weights(b), weights(g), weights(r)]
            } else {
                vec![weights(brightness)]
            },
        }
    }

    #[inline(never)]
    fn blend_monochrome(
        &self,
        pixels: &mut [u32],
        stride: usize,
        tile: Tile<'_, u8>,
        blocks: &mut Vec<Block>,
    ) {
        let [weights] = self.weights.as_slice() else {
            return;
        };
        self.blend(pixels, stride, tile, blocks, |coverage| {
            (*coverage != [0; BLOCK])
                .then(|| coverage.map(|coverage| weights[usize::from(coverage)]))
        });
    }

    #[inline(never)]
    fn blend_subpixel(
        &self,
        pixels: &mut [u32],
        stride: usize,
        tile: Tile<'_, u32>,
        is_bgr: bool,
        blocks: &mut Vec<Block>,
    ) {
        let [blue, green, red] = self.weights.as_slice() else {
            return;
        };
        self.blend(pixels, stride, tile, blocks, |coverage| {
            let [a, b, c, d] = *coverage;
            ((a | b | c | d) & 0x00ff_ffff != 0).then(|| {
                coverage.map(|coverage| {
                    let [mut b, g, mut r, _] = coverage.to_le_bytes().map(usize::from);
                    if is_bgr {
                        std::mem::swap(&mut b, &mut r);
                    }
                    // The window stays as transparent as it is.
                    [blue[b][0], green[g][0], red[r][0], 0]
                })
            })
        });
    }

    /// Blends the color over the pixels under a tile, which starts at the first of `pixels`, whose
    /// rows are `stride` apart. `weights` tells how strongly in each block, if at all.
    ///
    /// The weights of a pixel are stored one pixel at a time and loaded for a whole block. Right
    /// after the stores, a processor has to wait for that. So the weights of many blocks are
    /// looked up before the first one is blended.
    #[inline(always)]
    fn blend<T: Texel>(
        &self,
        pixels: &mut [u32],
        stride: usize,
        tile: Tile<'_, T>,
        blocks: &mut Vec<Block>,
        weights: impl Fn(&[T; BLOCK]) -> Option<[Channels; BLOCK]>,
    ) {
        debug_assert!(tile.is_padded);
        let width = tile.width.next_multiple_of(BLOCK);
        let rows = (TEXELS / width).max(1);
        for first in (0..tile.height).step_by(rows) {
            blocks.clear();
            for y in first..tile.height.min(first + rows) {
                let texels = tile.texels[y * tile.stride..][..width].as_chunks().0;
                blocks.extend(texels.iter().enumerate().filter_map(|(index, texels)| {
                    let weights = weights(texels)?;
                    let offset = y * stride + index * BLOCK;
                    Some(Block { offset, weights })
                }));
            }
            for Block { offset, weights } in &*blocks {
                if let Some(pixels) = pixels[*offset..].first_chunk_mut() {
                    blend::blend_weighted(pixels, &self.channels, weights);
                }
            }
        }
    }
}

/// Calls `blend` with pixels that go on long enough for a tile in whole blocks. In the bottom
/// right corner of the canvas, that takes a copy.
fn with_whole_blocks<T>(
    pixels: &mut [u32],
    stride: usize,
    tile: &Tile<'_, T>,
    blend: impl FnOnce(&mut [u32]),
) {
    let length = (tile.height - 1) * stride + tile.width.next_multiple_of(BLOCK);
    if length <= pixels.len() {
        return blend(pixels);
    }
    let mut copy = pixels.to_vec();
    copy.resize(length, 0);
    blend(&mut copy);
    pixels.copy_from_slice(&copy[..pixels.len()]);
}

/// Whether a sprite can cover a pixel of `region`. Of a frame that changed in a few places, most
/// can't, so this comes before anything that takes longer.
fn reaches(
    bounds: &Bounds<ScaledPixels>,
    transformation: &TransformationMatrix,
    region: DamageRegion,
) -> bool {
    let Bounds { origin, size } = transformed_bounds(transformation, *bounds);
    let [left, top] = [origin.x.as_f32(), origin.y.as_f32()];
    left <= region.right as f32
        && top <= region.bottom as f32
        && left + size.width.as_f32() >= region.left as f32
        && top + size.height.as_f32() >= region.top as f32
}

/// Finds out which pixels a sprite covers, and makes a tile with their coverage.
fn place<'a, T: Texel>(
    tile: Tile<'a, T>,
    bounds: &Bounds<ScaledPixels>,
    mask: &ContentMask<ScaledPixels>,
    transformation: &TransformationMatrix,
    region: DamageRegion,
    buffer: &'a mut Vec<T>,
) -> Option<(DamageRegion, Tile<'a, T>)> {
    let transformed = transformed_bounds(transformation, *bounds);
    let area = covered(&transformed, mask, region);
    if area.is_empty() {
        return None;
    }
    let [[xx, xy], [yx, yy]] = transformation.rotation_scale;
    if xy != 0.0 || yx != 0.0 {
        let tile = rotate(tile, bounds, transformation, area, buffer)?;
        return Some((area, tile));
    }
    let origin = transformed.origin.map(|position| position.as_f32());
    let size = transformed.size.map(|length| length.as_f32());
    let columns = area.left..area.right;
    let rows = area.top..area.bottom;
    let is_whole = |position: f32| position as i32 as f32 == position;
    let shrinks_by = |factor: usize| {
        xx > 0.0
            && yy > 0.0
            && is_whole(origin.x)
            && is_whole(origin.y)
            && size.width * factor as f32 == tile.width as f32
            && size.height * factor as f32 == tile.height as f32
    };
    let from = |start: f32, range: &Range<i32>| {
        (range.start - start as i32) as usize..(range.end - start as i32) as usize
    };
    if shrinks_by(1) {
        let part = tile.part(from(origin.x, &columns), from(origin.y, &rows), buffer);
        return Some((area, part));
    }
    // GPUI rasterizes icons at twice their size.
    if shrinks_by(2) {
        let (columns, rows) = (from(origin.x, &columns), from(origin.y, &rows));
        let part = Tile::build(buffer, columns.len(), rows.len(), |y, row| {
            tile.halve_row(columns.clone(), rows.start + y, row);
        });
        return Some((area, part));
    }
    // A mirrored sprite starts at its right or bottom edge.
    let along = |scale: f32, start: f32, length: f32| {
        if scale < 0.0 {
            (start + length, -length)
        } else {
            (start, length)
        }
    };
    let (left, width) = along(xx, origin.x, size.width);
    let (top, height) = along(yy, origin.y, size.height);
    let (across, down) = (columns.len(), rows.len());
    let columns = Position::along(columns, left, width, tile.width);
    let mut scaler = Scaler::new(columns, tile.width);
    let rows = Position::along(rows, top, height, tile.height).collect::<Vec<_>>();
    let scaled = Tile::build(buffer, across, down, |y, row| {
        scaler.sample_row(&tile, rows[y], row);
    });
    Some((area, scaled))
}

fn rotate<'a, T: Texel>(
    tile: Tile<'_, T>,
    bounds: &Bounds<ScaledPixels>,
    transformation: &TransformationMatrix,
    area: DamageRegion,
    buffer: &'a mut Vec<T>,
) -> Option<Tile<'a, T>> {
    let [[xx, xy], [yx, yy]] = transformation.rotation_scale;
    let [translate_x, translate_y] = transformation.translation;
    let determinant = xx * yy - xy * yx;
    if determinant == 0.0 || !determinant.is_finite() {
        return None;
    }
    let [left, top] = [bounds.origin.x, bounds.origin.y].map(|position| position.as_f32());
    let [width, height] = [bounds.size.width, bounds.size.height].map(|length| length.as_f32());
    let corners = [
        (left, top),
        (left + width, top),
        (left + width, top + height),
        (left, top + height),
    ]
    .map(|(x, y)| {
        // Graphics hardware also rounds corners to 1/256 of a pixel.
        [xx * x + xy * y + translate_x, yx * x + yy * y + translate_y]
            .map(|position| (position * 256.0).round() as i64)
    });
    let columns = (area.right - area.left) as usize;
    let rows = (area.bottom - area.top) as usize;
    Some(Tile::build(buffer, columns, rows, |row, texels| {
        let y = area.top + row as i32;
        let columns = columns_inside(&corners, y);
        let from_top = y as f32 + 0.5 - translate_y;
        for x in columns.start.max(area.left)..columns.end.min(area.right) {
            let from_left = x as f32 + 0.5 - translate_x;
            let across = (yy * from_left - xy * from_top) / determinant;
            let down = (xx * from_top - yx * from_left) / determinant;
            texels[(x - area.left) as usize] = tile.sample(
                Position::new((across - left) / width, tile.width),
                Position::new((down - top) / height, tile.height),
            );
        }
    }))
}

/// The pixels of row `y` whose centers are inside a convex shape. Its corners are given in 1/256
/// of a pixel. A center on the left or upper edge is inside, one on the others isn't.
fn columns_inside(corners: &[[i64; 2]; 4], y: i32) -> Range<i32> {
    let center = i64::from(y) * 256 + 128;
    let (mut start, mut end) = (i32::MAX, i32::MIN);
    for (index, from) in corners.iter().enumerate() {
        let to = corners[(index + 1) % corners.len()];
        let (upper, lower) = if from[1] < to[1] {
            (*from, to)
        } else {
            (to, *from)
        };
        if !(upper[1]..lower[1]).contains(&center) {
            continue;
        }
        // The first pixel whose center isn't to the left of where the edge crosses the row.
        let height = lower[1] - upper[1];
        let crossing = upper[0] * height + (lower[0] - upper[0]) * (center - upper[1]);
        let column = -(128 * height - crossing).div_euclid(256 * height);
        let column = column.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        start = start.min(column);
        end = end.max(column);
    }
    start..end
}

pub(crate) fn transformed_bounds(
    matrix: &TransformationMatrix,
    bounds: Bounds<ScaledPixels>,
) -> Bounds<ScaledPixels> {
    let [[xx, xy], [yx, yy]] = matrix.rotation_scale;
    let [tx, ty] = matrix.translation;
    // As integers, all six numbers are compared at once.
    if [xx, xy, yx, yy, tx, ty].map(f32::to_bits)
        == [1.0, 0.0, 0.0, 1.0, 0.0, 0.0].map(f32::to_bits)
    {
        return bounds;
    }
    let [first, rest @ ..] = [
        bounds.origin,
        bounds.top_right(),
        bounds.bottom_left(),
        bounds.bottom_right(),
    ]
    .map(|p| {
        gpui::point(
            ScaledPixels(xx * p.x.0 + xy * p.y.0 + tx),
            ScaledPixels(yx * p.x.0 + yy * p.y.0 + ty),
        )
    });
    Bounds::from_corners(
        rest.iter().fold(first, |min, p| min.min(p)),
        rest.iter().fold(first, |max, p| max.max(p)),
    )
}
