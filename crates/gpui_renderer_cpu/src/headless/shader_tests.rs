//! Compares what this crate draws with what the shaders of `gpui_renderer_wgpu` draw.
//!
//! The scenes are random, but the same in every run. The limits hold for llvmpipe, whose rounding
//! of edges and texture positions this crate follows. Other drivers round in their own way, so
//! nothing is compared with them.

use std::borrow::Cow;

use anyhow::{Context as _, Result};
#[cfg(gpui_corner_curve)]
use gpui::CornerCurve;
use gpui::{
    AtlasKey, AtlasTile, Background, BgraImage, BorderStyle, Bounds, ColorSpace, ContentMask,
    Corners, DevicePixels, Edges, FillOptions, FillRule, FontId, GlyphId, Hsla, ImageId,
    MonochromeSprite, PaintedPath, PathBuilder, PathStyle, Pixels, PlatformAtlas,
    PlatformHeadlessRenderer, Point, PolychromeSprite, Primitive, Quad, Radians, RenderGlyphParams,
    RenderImageParams, RenderSvgParams, ScaledPixels, Scene, Shadow, Size, SubpixelSprite,
    TransformationMatrix, Underline, checkerboard, hsla, linear_color_stop, linear_gradient,
    pattern_slash, point, px, size,
};
use gpui_renderer_wgpu::WgpuHeadlessRenderer;

use super::CpuHeadlessRenderer;
use crate::{
    Canvas, CpuRenderer, DamageRegion,
    frame::{Batches, COSTLY, Plan},
};

/// How many scenes each test draws, and the width and height of each.
const SCENES: u32 = 150;
const SIDE: i32 = 160;

/// How far any channel of a pixel may be off. Every layer rounds its result, and so does this
/// crate, but not the same way.
const TOLERANCE: u8 = 2;

/// Pseudorandom numbers that are the same in every run.
#[derive(Clone)]
struct Random(u32);

impl Random {
    fn new(seed: u32) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9) | 1)
    }

    fn below(&mut self, end: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0 % end
    }

    fn chance(&mut self, out_of: u32) -> bool {
        self.below(out_of) == 0
    }

    fn pick<T: Copy>(&mut self, values: &[T]) -> T {
        values[self.below(values.len() as u32) as usize]
    }

    fn eighths(&mut self, end: u32) -> f32 {
        self.below(end * 8) as f32 / 8.0
    }

    fn color(&mut self) -> Hsla {
        let alpha = self.pick(&[0.0, 0.3, 0.55, 0.8, 1.0, 1.0]);
        hsla(
            self.below(100) as f32 / 100.0,
            self.below(5) as f32 / 4.0,
            self.below(9) as f32 / 8.0,
            alpha,
        )
    }

    fn bounds(&mut self, scale: f32) -> Bounds<ScaledPixels> {
        let at = |random: &mut Self| random.eighths(170) - 20.0;
        let origin = [at(self), at(self)];
        let length = |random: &mut Self| random.eighths(70) + 0.125;
        let size = [length(self), length(self)];
        scaled(origin, size, scale)
    }

    /// A mask along whole pixels, as [`gpui::Window`] makes them.
    fn mask(&mut self, scale: f32) -> ContentMask<ScaledPixels> {
        let bounds = if self.chance(3) {
            self.bounds(scale)
        } else {
            scaled([0.0; 2], [SIDE as f32; 2], 1.0)
        };
        ContentMask {
            bounds: bounds
                .map_origin(|value| value.floor())
                .map_size(|size| size.ceil()),
        }
    }

    fn background(&mut self) -> Background {
        match self.below(5) {
            0 | 1 => self.color().into(),
            2 => {
                let start = self.pick(&[0.0, 0.2, 0.5]);
                let end = self.pick(&[1.0, 0.7, 0.4]);
                let angle = self.pick(&[0.0, 90.0, 180.0, 270.0, 45.0, 30.5, -160.0, 400.0]);
                linear_gradient(
                    angle,
                    linear_color_stop(self.color(), start),
                    linear_color_stop(self.color(), end),
                )
                .color_space(self.pick(&[ColorSpace::Srgb, ColorSpace::Oklab]))
            }
            3 => {
                let width = self.pick(&[1.0, 2.0, 3.5]);
                pattern_slash(self.color(), width, self.pick(&[2.0, 5.0, 8.0]))
            }
            _ => checkerboard(self.color(), self.pick(&[2.0, 5.0, 7.5])),
        }
    }

    fn radii(&mut self, scale: f32) -> Corners<ScaledPixels> {
        let mut radius = || ScaledPixels(self.pick(&[0.0, 1.0, 4.0, 8.0, 12.5, 24.0]) * scale);
        let first = radius();
        let radii = Corners {
            top_left: first,
            top_right: radius(),
            bottom_right: radius(),
            bottom_left: radius(),
        };
        if self.chance(2) {
            Corners::all(first)
        } else {
            radii
        }
    }

    #[cfg(gpui_corner_curve)]
    fn curve(&mut self) -> CornerCurve {
        self.pick(&[
            CornerCurve::Circular,
            CornerCurve::Circular,
            CornerCurve::Continuous,
        ])
    }
}

fn scaled(origin: [f32; 2], extent: [f32; 2], scale: f32) -> Bounds<ScaledPixels> {
    let scaled = |value: f32| ScaledPixels(value * scale);
    Bounds {
        origin: point(scaled(origin[0]), scaled(origin[1])),
        size: size(scaled(extent[0]), scaled(extent[1])),
    }
}

fn quad(random: &mut Random, scale: f32) -> Primitive {
    let widths = |random: &mut Random| {
        let mut width = || ScaledPixels(random.pick(&[0.0, 1.0, 1.0, 2.0, 3.5, 6.0, 25.0]) * scale);
        let first = width();
        let widths = Edges {
            top: first,
            right: width(),
            bottom: width(),
            left: width(),
        };
        match random.below(4) {
            0 => widths,
            1 | 2 => Edges::all(first),
            _ => Edges::default(),
        }
    };
    let border_widths = widths(random);
    Quad {
        order: 0,
        border_style: random.pick(&[BorderStyle::Solid, BorderStyle::Solid, BorderStyle::Dashed]),
        #[cfg(gpui_corner_curve)]
        corner_curve: random.curve(),
        bounds: random.bounds(scale),
        content_mask: random.mask(scale),
        background: random.background(),
        border_color: random.color(),
        corner_radii: if random.chance(3) {
            Corners::default()
        } else {
            random.radii(scale)
        },
        border_widths,
    }
    .into()
}

fn shadow(random: &mut Random, scale: f32) -> Primitive {
    let shape_bounds = random.bounds(scale);
    let shape_corner_radii = random.radii(scale);
    let blur_radius = ScaledPixels(random.pick(&[0.0, 0.5, 2.0, 5.0, 9.0]) * scale);
    let inset = random.chance(3);
    Shadow {
        order: 0,
        blur_radius,
        bounds: if inset {
            let grow = ScaledPixels(random.eighths(6) * scale);
            shape_bounds.dilate(grow)
        } else {
            shape_bounds.dilate(blur_radius * 3.0)
        },
        corner_radii: if inset {
            random.radii(scale)
        } else {
            Corners::default()
        },
        content_mask: random.mask(scale),
        color: random.color(),
        shape_bounds,
        shape_corner_radii,
        inset: inset.into(),
        #[cfg(gpui_corner_curve)]
        corner_curve: random.curve(),
        pad: 0,
    }
    .into()
}

fn underline(random: &mut Random, scale: f32) -> Primitive {
    let wave_thickness = random.pick(&[1.0, 1.5, 2.0, 3.0]) * scale;
    let wavy = !random.chance(3);
    let mut bounds = random.bounds(scale);
    let thickness = wave_thickness.round();
    bounds.size.height = ScaledPixels(if wavy {
        wave_thickness * 3.0
    } else {
        thickness
    });
    Underline {
        order: 0,
        wave_thickness: ScaledPixels(wave_thickness),
        bounds,
        content_mask: random.mask(scale),
        color: random.color(),
        thickness: ScaledPixels(thickness),
        wavy: wavy.into(),
    }
    .into()
}

fn path(random: &mut Random, scale: f32) -> Primitive {
    let origin = [random.eighths(130), random.eighths(130)];
    let extent = random.pick(&[8.0, 25.0, 60.0]);
    let at = |random: &mut Random| {
        let mut along = |start: f32| px(start + random.below(1000) as f32 / 1000.0 * extent);
        let x = along(origin[0]);
        point(x, along(origin[1]))
    };
    let is_stroke = random.chance(3);
    let mut builder = if is_stroke {
        let builder = PathBuilder::stroke(px(random.pick(&[0.5, 1.0, 2.5, 7.0])));
        if random.chance(3) {
            builder.dash_array(&[px(6.0), px(3.0)])
        } else {
            builder
        }
    } else {
        PathBuilder::fill().with_style(PathStyle::Fill(FillOptions {
            fill_rule: random.pick(&[FillRule::EvenOdd, FillRule::NonZero]),
        }))
    };
    builder.move_to(at(random));
    for _ in 0..2 + random.below(5) {
        let to = at(random);
        match random.below(4) {
            0 | 1 => builder.line_to(to),
            2 => builder.curve_to(to, at(random)),
            _ => builder.cubic_bezier_to(to, at(random), at(random)),
        }
    }
    if random.chance(2) {
        builder.close();
    }
    let mask = random.mask(1.0);
    PaintedPath::new(
        builder.build().expect("the path is finite"),
        scale,
        ContentMask {
            bounds: mask.bounds.map(|value| px(value.as_f32() / scale)),
        },
        random.background(),
    )
    .into()
}

/// The size of a tile in pixels and what it is for.
const TILES: [(TileKind, i32, i32); 8] = [
    (TileKind::Monochrome, 8, 13),
    (TileKind::Monochrome, 24, 24),
    (TileKind::Subpixel, 9, 12),
    (TileKind::Subpixel, 21, 18),
    (TileKind::Opaque, 24, 16),
    (TileKind::Opaque, 5, 7),
    (TileKind::Translucent, 20, 20),
    (TileKind::Translucent, 33, 9),
];

#[derive(Clone, Copy, PartialEq)]
enum TileKind {
    Monochrome,
    Subpixel,
    Opaque,
    Translucent,
}

/// Fills a tile with shapes whose edges are as soft as those of glyphs and photos.
fn texels(kind: TileKind, width: i32, height: i32) -> Vec<u8> {
    let wave = |x: i32, y: i32, phase: f32| {
        let (x, y) = (x as f32 / 2.0 + phase, y as f32 / 3.0 - phase);
        ((x.sin() + y.cos()) * 200.0 + 100.0).clamp(0.0, 255.0) as u8
    };
    (0..height)
        .flat_map(|y| (0..width).map(move |x| (x, y)))
        .flat_map(|(x, y)| {
            let colors = [wave(x, y, 0.0), wave(x, y, 0.3), wave(x, y, 0.6)];
            let [b, g, r] = colors;
            match kind {
                TileKind::Monochrome => vec![b],
                TileKind::Subpixel => vec![b, g, r, 0],
                TileKind::Opaque => vec![b, g, r, 255],
                TileKind::Translucent => vec![b, g, r, wave(y, x, 1.0)],
            }
        })
        .collect()
}

fn insert_tiles(atlas: &dyn PlatformAtlas) -> Result<Vec<AtlasTile>> {
    TILES
        .iter()
        .enumerate()
        .map(|(id, &(kind, width, height))| {
            let size = size(DevicePixels(width), DevicePixels(height));
            let key = match kind {
                TileKind::Monochrome => AtlasKey::Svg(RenderSvgParams {
                    path: format!("{id}").into(),
                    size,
                }),
                TileKind::Subpixel => AtlasKey::Glyph(RenderGlyphParams {
                    font_id: FontId(0),
                    glyph_id: GlyphId(id as u32),
                    font_size: Pixels::from(16.0),
                    subpixel_variant: Point::default(),
                    scale_factor: 1.0,
                    is_emoji: false,
                    subpixel_rendering: true,
                    dilation: 0,
                }),
                TileKind::Opaque | TileKind::Translucent => AtlasKey::Image(RenderImageParams {
                    image_id: ImageId(id),
                    frame_index: 0,
                }),
            };
            atlas
                .get_or_insert_with(key, &mut || {
                    Ok(Some((size, Cow::Owned(texels(kind, width, height)))))
                })?
                .context("the atlas is full")
        })
        .collect()
}

/// Where a sprite is drawn: on whole pixels and 1:1, or anywhere at any size.
fn sprite_bounds(random: &mut Random, tile: &AtlasTile, scale: f32) -> Bounds<ScaledPixels> {
    let extent = tile.bounds.size.map(|length| length.0 as f32);
    let whole = |random: &mut Random| random.below(170) as f32 - 20.0;
    match random.below(4) {
        0 | 1 => scaled(
            [whole(random), whole(random)],
            [extent.width, extent.height],
            1.0,
        ),
        2 => {
            let origin = [random.eighths(150), random.eighths(150)];
            scaled(origin, [extent.width, extent.height], 1.0)
        }
        _ => random.bounds(scale),
    }
}

fn transformation(random: &mut Random, bounds: &Bounds<ScaledPixels>) -> TransformationMatrix {
    let center = bounds.center();
    let transformation = match random.below(6) {
        0 => TransformationMatrix::unit().rotate(Radians(random.below(628) as f32 / 100.0)),
        1 => TransformationMatrix::unit().scale(size(
            random.pick(&[0.5, 1.5, -1.0]),
            random.pick(&[0.75, 2.0, 1.0]),
        )),
        _ => return TransformationMatrix::unit(),
    };
    TransformationMatrix::unit()
        .translate(center)
        .compose(transformation)
        .translate(center.map(|value| ScaledPixels(-value.as_f32())))
}

fn monochrome(random: &mut Random, scale: f32, tiles: &[AtlasTile]) -> Primitive {
    let tile = tiles[random.pick(&[0, 1])];
    let bounds = sprite_bounds(random, &tile, scale);
    MonochromeSprite {
        order: 0,
        animation: Default::default(),
        tile,
        bounds,
        content_mask: random.mask(scale),
        color: random.color(),
        transformation: transformation(random, &bounds),
    }
    .into()
}

fn subpixel(random: &mut Random, scale: f32, tiles: &[AtlasTile]) -> Primitive {
    let tile = tiles[random.pick(&[2, 3])];
    let bounds = sprite_bounds(random, &tile, scale);
    SubpixelSprite {
        order: 0,
        pad: 0,
        tile,
        bounds,
        content_mask: random.mask(scale),
        color: random.color(),
        transformation: transformation(random, &bounds),
    }
    .into()
}

fn image(random: &mut Random, scale: f32, tiles: &[AtlasTile]) -> Primitive {
    let mut tile = tiles[random.pick(&[4, 5, 6, 7])];
    if random.chance(4) {
        tile.bounds.origin.x += DevicePixels(1);
        tile.bounds.origin.y += DevicePixels(2);
        tile.bounds.size.width -= DevicePixels(3);
        tile.bounds.size.height -= DevicePixels(3);
        tile.padding = u32::from_le_bytes([77, 128, 0, 190]);
    }
    let sprite = PolychromeSprite {
        order: 0,
        #[cfg(gpui_corner_curve)]
        corner_curve: random.curve(),
        pad: 0,
        tile,
        grayscale: random.chance(4).into(),
        opacity: random.pick(&[1.0, 1.0, 0.6]),
        bounds: sprite_bounds(random, &tile, scale),
        content_mask: random.mask(scale),
        corner_radii: if random.chance(2) {
            Corners::default()
        } else {
            random.radii(scale)
        },
    };
    #[cfg(gpui_premultiplied_alpha)]
    if random.chance(4) {
        return sprite.with_premultiplied_alpha().into();
    }
    sprite.into()
}

struct Renderers {
    cpu: CpuHeadlessRenderer,
    cpu_tiles: Vec<AtlasTile>,
    gpu: WgpuHeadlessRenderer,
    gpu_tiles: Vec<AtlasTile>,
}

impl Renderers {
    /// Returns `None` if the shaders don't run on llvmpipe.
    fn new() -> Result<Option<Self>> {
        let cpu = CpuHeadlessRenderer::new();
        let gpu = WgpuHeadlessRenderer::new()?;
        let name = gpu.adapter_name();
        if !name.contains("llvmpipe") {
            eprintln!("nothing is compared with {name}");
            return Ok(None);
        }
        Ok(Some(Self {
            cpu_tiles: insert_tiles(&*cpu.sprite_atlas())?,
            gpu_tiles: insert_tiles(&*gpu.sprite_atlas())?,
            cpu,
            gpu,
        }))
    }

    fn draw(
        &mut self,
        primitives: impl Fn(&[AtlasTile]) -> Vec<Primitive>,
    ) -> Result<[BgraImage; 2]> {
        let scene = |tiles: &[AtlasTile]| {
            let mut scene = Scene::default();
            for primitive in primitives(tiles) {
                scene.insert_primitive(primitive);
            }
            scene.finish();
            scene
        };
        let extent = Size {
            width: DevicePixels(SIDE),
            height: DevicePixels(SIDE),
        };
        Ok([
            self.cpu
                .render_scene_to_image(&scene(&self.cpu_tiles), extent)?,
            self.gpu
                .render_scene_to_image(&scene(&self.gpu_tiles), extent)?,
        ])
    }
}

/// How many pixels may differ by more than [`TOLERANCE`] in all scenes of a test, and how far.
struct Exceptions {
    pixels: usize,
    difference: u8,
}

const NO_EXCEPTIONS: Exceptions = Exceptions {
    pixels: 0,
    difference: 0,
};

/// Positions between two texels are rounded to 1/256 of the distance between them. What is left
/// of the position after scaling or rotating can make it round the other way. Mesa's software
/// renderers round more of them differently on ARM.
const ROUNDED_TEXTURE_POSITIONS: Exceptions = Exceptions {
    pixels: if cfg!(target_arch = "aarch64") {
        1000
    } else {
        10
    },
    difference: 5,
};

/// Draws scenes of one to six primitives, which often overlap, over an opaque background.
#[track_caller]
fn assert_matches_shaders(
    primitive: impl Fn(&mut Random, f32, &[AtlasTile]) -> Primitive,
    exceptions: Exceptions,
) -> Result<()> {
    let Some(mut renderers) = Renderers::new()? else {
        return Ok(());
    };
    let mut exceptional = 0;
    for seed in 1..=SCENES {
        let [cpu, gpu] = renderers.draw(|tiles| {
            let mut random = Random::new(seed);
            let scale = random.pick(&[1.0, 1.25, 1.5, 2.0]);
            let bounds = scaled([0.0; 2], [SIDE as f32; 2], 1.0);
            let background = Quad {
                bounds,
                content_mask: ContentMask { bounds },
                background: random
                    .pick(&[gpui::white(), gpui::black(), gpui::blue()])
                    .into(),
                ..Quad::default()
            };
            let primitives = (0..=seed % 6).map(|_| primitive(&mut random, scale, tiles));
            std::iter::once(background.into())
                .chain(primitives)
                .collect()
        })?;
        for (index, (cpu, gpu)) in cpu.pixels().iter().zip(gpu.pixels()).enumerate() {
            let channels = cpu.iter().zip(gpu);
            let difference = channels.map(|(cpu, gpu)| cpu.abs_diff(*gpu)).max();
            if difference <= Some(TOLERANCE) {
                continue;
            }
            exceptional += 1;
            let (x, y) = (index as i32 % SIDE, index as i32 / SIDE);
            assert!(
                difference <= Some(exceptions.difference) && exceptional <= exceptions.pixels,
                "pixel ({x}, {y}) of scene {seed} is {cpu:?} instead of {gpu:?}, \
                 the {exceptional}. exception",
            );
        }
    }
    Ok(())
}

#[test]
fn quads_match_the_shaders() -> Result<()> {
    // Dashes follow the angle around the middle of a corner. That pixel itself has none.
    let middles_of_corners = Exceptions {
        pixels: 3,
        difference: 255,
    };
    assert_matches_shaders(|random, scale, _| quad(random, scale), middles_of_corners)
}

#[test]
fn shadows_match_the_shaders() -> Result<()> {
    assert_matches_shaders(|random, scale, _| shadow(random, scale), NO_EXCEPTIONS)
}

#[test]
fn underlines_match_the_shaders() -> Result<()> {
    assert_matches_shaders(|random, scale, _| underline(random, scale), NO_EXCEPTIONS)
}

#[test]
fn paths_match_the_shaders() -> Result<()> {
    assert_matches_shaders(|random, scale, _| path(random, scale), NO_EXCEPTIONS)
}

#[test]
fn monochrome_sprites_match_the_shaders() -> Result<()> {
    assert_matches_shaders(monochrome, ROUNDED_TEXTURE_POSITIONS)
}

#[test]
fn subpixel_sprites_match_the_shaders() -> Result<()> {
    // The edge of a rotated sprite can also run through the center of a pixel, give or take the
    // rounding of its corners.
    let edges = Exceptions {
        difference: 255,
        ..ROUNDED_TEXTURE_POSITIONS
    };
    assert_matches_shaders(subpixel, edges)
}

#[test]
fn images_match_the_shaders() -> Result<()> {
    assert_matches_shaders(image, ROUNDED_TEXTURE_POSITIONS)
}

fn any(random: &mut Random, scale: f32, tiles: &[AtlasTile]) -> Primitive {
    match random.below(7) {
        0 => quad(random, scale),
        1 => shadow(random, scale),
        2 => underline(random, scale),
        3 => path(random, scale),
        4 => monochrome(random, scale, tiles),
        5 => subpixel(random, scale, tiles),
        _ => image(random, scale, tiles),
    }
}

#[test]
fn primitives_of_all_kinds_match_the_shaders() -> Result<()> {
    assert_matches_shaders(any, ROUNDED_TEXTURE_POSITIONS)
}

#[test]
fn primitives_of_all_kinds_look_the_same_in_bands() -> Result<()> {
    let mut renderer = CpuRenderer::default();
    let tiles = insert_tiles(&**renderer.sprite_atlas())?;
    // Two regions side by side, and one below.
    let regions = [[0, 3, 70, 100], [70, 0, SIDE, 90], [20, 100, 150, SIDE]];
    let regions = regions.map(|[left, top, right, bottom]| DamageRegion {
        left,
        top,
        right,
        bottom,
    });
    for seed in 1..=SCENES {
        let mut random = Random::new(seed);
        let scale = random.pick(&[1.0, 1.25, 1.5, 2.0]);
        let mut scene = Scene::default();
        for _ in 0..40 {
            scene.insert_primitive(any(&mut random, scale, &tiles));
        }
        scene.finish();
        let [whole, bands] = [(1, usize::MAX), (3, 16)].map(|(threads, rows)| {
            let mut pixels = vec![0x8080_8080; (SIDE * SIDE) as usize];
            let canvas = Canvas::new(&mut pixels, SIDE as usize, SIDE as usize);
            renderer.draw_regions(&scene, canvas, &regions, Plan { threads, rows });
            pixels
        });
        assert!(whole == bands, "scene {seed} has other pixels in bands");
    }
    Ok(())
}

/// A primitive that is large enough to have hidden parts, or to hide parts of others.
fn large(random: &mut Random, scale: f32, tiles: &[AtlasTile]) -> Primitive {
    let bounds = |random: &mut Random| {
        let mut along = |end| random.eighths(end) * scale;
        let origin = [along(200) - 40.0, along(200) - 40.0];
        scaled(origin, [along(300) + 40.0, along(300) + 40.0], 1.0)
    };
    let mask = |random: &mut Random| ContentMask {
        bounds: if random.chance(3) {
            bounds(random)
                .map_origin(|value| value.floor())
                .map_size(|size| size.ceil())
        } else {
            scaled([0.0; 2], [1000.0; 2], 1.0)
        },
    };
    let opaque = |random: &mut Random| hsla(random.below(100) as f32 / 100.0, 0.7, 0.5, 1.0);
    match (random.below(8), image(random, scale, tiles)) {
        (0, Primitive::PolychromeSprite(mut sprite)) => {
            sprite.bounds = bounds(random);
            sprite.content_mask = mask(random);
            sprite.into()
        }
        (1, _) => {
            let Primitive::Shadow(mut shadow) = shadow(random, scale) else {
                unreachable!("a shadow is a shadow");
            };
            shadow.shape_bounds = bounds(random);
            shadow.content_mask = mask(random);
            shadow.bounds = shadow.shape_bounds.dilate(shadow.blur_radius * 3.0);
            shadow.into()
        }
        (kind, _) => {
            let Primitive::Quad(mut quad) = quad(random, scale) else {
                unreachable!("a quad is a quad");
            };
            quad.bounds = bounds(random);
            quad.content_mask = mask(random);
            if kind < 6 {
                let start = linear_color_stop(opaque(random), 0.0);
                quad.background = match kind {
                    2 | 3 => opaque(random).into(),
                    _ => linear_gradient(
                        random.pick(&[0.0, 90.0, 135.0, 30.5]),
                        start,
                        linear_color_stop(opaque(random), 1.0),
                    ),
                };
            }
            quad.into()
        }
    }
}

/// A band of fewer than [`COSTLY`] pixels leaves out nothing that is hidden.
#[test]
fn backgrounds_look_the_same_without_their_hidden_parts() -> Result<()> {
    const SIDE: usize = 320;
    let mut renderer = CpuRenderer::default();
    let tiles = insert_tiles(&**renderer.sprite_atlas())?;
    let everything = DamageRegion {
        left: 0,
        top: 0,
        right: SIDE as i32,
        bottom: SIDE as i32,
    };
    for seed in 1..=2 * SCENES {
        let mut random = Random::new(seed);
        let scale = random.pick(&[1.0, 1.25, 1.5, 2.0]);
        let mut scene = Scene::default();
        for _ in 0..12 {
            scene.insert_primitive(match random.below(4) {
                0 => any(&mut random, scale, &tiles),
                _ => large(&mut random, scale, &tiles),
            });
        }
        scene.finish();
        let [whole, bands] = [usize::MAX, (COSTLY as usize - 1) / SIDE].map(|rows| {
            let mut pixels = vec![0x8080_8080; SIDE * SIDE];
            let canvas = Canvas::new(&mut pixels, SIDE, SIDE);
            renderer.draw_regions(&scene, canvas, &[everything], Plan { threads: 1, rows });
            pixels
        });
        assert!(whole == bands, "scene {seed} differs");
    }
    Ok(())
}

#[test]
fn leaving_out_what_panels_hide_changes_no_pixel() -> Result<()> {
    let mut renderer = CpuRenderer::default();
    let tiles = insert_tiles(&**renderer.sprite_atlas())?;
    let whole = DamageRegion {
        left: 0,
        top: 0,
        right: SIDE,
        bottom: SIDE,
    };
    let mut hidden = 0;
    for seed in 1..=SCENES {
        let mut random = Random::new(seed);
        let scale = random.pick(&[1.0, 1.25, 1.5, 2.0]);
        let mut scene = Scene::default();
        for _ in 0..=random.below(6) {
            let (left, width) = (random.eighths(120), 40.0 + random.eighths(80));
            let top = random.pick(&[0.0, 0.0, 0.0, 0.5, 7.25]);
            let bounds = scaled([left, top], [width, SIDE as f32], 1.0);
            scene.insert_primitive(Quad {
                bounds,
                content_mask: ContentMask { bounds },
                background: random.background(),
                ..Quad::default()
            });
            for _ in 0..random.below(8) {
                scene.insert_primitive(any(&mut random, scale, &tiles));
            }
        }
        scene.finish();
        let panels = Batches::new(&scene).panels(whole);
        hidden += usize::from(!panels.in_front_of(None, whole).eq([whole]));
        // Bands of 16 rows are too small for panels.
        let [once, bands] = [usize::MAX, 16].map(|rows| {
            let mut pixels = vec![0x8080_8080; (SIDE * SIDE) as usize];
            let canvas = Canvas::new(&mut pixels, SIDE as usize, SIDE as usize);
            renderer.draw_regions(&scene, canvas, &[whole], Plan { threads: 1, rows });
            pixels
        });
        assert!(once == bands, "scene {seed} has other pixels");
    }
    assert!(hidden > SCENES as usize / 4, "only {hidden} have panels");
    Ok(())
}
