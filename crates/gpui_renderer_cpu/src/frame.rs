//! Draws frames in bands of rows, large ones on several threads.
//!
//! These are scoped threads because a band borrows the scene, the atlas and the memory of the
//! window. Tasks of GPUI's background executor have to own their data.

use std::{
    ops::Range,
    sync::{LazyLock, Mutex, PoisonError},
    thread,
};

use gpui::{
    BackgroundKind, Bounds, Corners, Edges, MonochromeSprite, PaintedPath, PolychromeSprite,
    PrimitiveBatch, Quad, ScaledPixels, Scene, Shadow, SubpixelSprite, Underline,
};
use smallvec::SmallVec;

use crate::{
    Canvas, DamageRegion,
    atlas::Tiles,
    glyph::{Glyphs, transformed_bounds},
    gradient::Ramps,
    image,
    paint::Strips,
    path::Paths,
    quad,
    renderer::{covered, first_center},
    shadow::Shadows,
    shape::Shapes,
    underline,
};

/// With fewer pixels to draw, one thread is done before others could help.
const LARGE: i64 = 300_000;

/// More pixels don't fit into the caches of most processors, but all layers of a band do.
const HUGE: i64 = 3_000_000;

/// How many primitives a band skips at once if none of them is in its rows.
const CHUNK: usize = 16;

/// Behind fewer pixels of an image, it takes longer to leave out what they hide.
const HIDDEN: i64 = 1 << 15;

/// With fewer pixels, a gradient, a pattern or an image is drawn whole, whatever hides it.
pub(crate) const COSTLY: i64 = 1 << 14;

/// Around fewer hidden pixels, drawing in parts takes longer than drawing them.
pub(crate) const COVERED: i64 = 1 << 11;

/// After cutting one of them into this many parts, it is drawn like that.
const MOST_PARTS: usize = 24;

/// After finding this many covers, a frame stops looking for more.
const MOST_COVERS: usize = 32;

/// Behind fewer pixels of a panel of a window, it takes longer to leave out what it hides.
const PANEL: i64 = 1 << 12;

/// How many panels are looked for in the rows of a band.
const PANELS: usize = 8;

/// How to draw a frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Plan {
    /// How many threads draw it, including the one that calls the renderer.
    pub(crate) threads: usize,
    /// How many rows a thread draws at a time.
    pub(crate) rows: usize,
}

fn pixels(region: &DamageRegion) -> i64 {
    i64::from(region.right - region.left) * i64::from(region.bottom - region.top)
}

impl Plan {
    pub(crate) fn new(regions: &[DamageRegion]) -> Self {
        static THREADS: LazyLock<usize> = LazyLock::new(|| {
            thread::available_parallelism().map_or(1, |threads| threads.get().min(4))
        });
        let pixels: i64 = regions.iter().map(pixels).sum();
        let threads = if pixels < LARGE { 1 } else { *THREADS };
        let rows = match threads {
            1 if pixels < HUGE => usize::MAX,
            // Glyphs at the border of two bands are drawn in two parts.
            1 => 256,
            // The shorter a band is, the less the other threads wait for the last one.
            _ => 64,
        };
        Self { threads, rows }
    }
}

/// What there is to draw.
pub(crate) struct Frame<'a> {
    pub(crate) batches: Batches<'a>,
    pub(crate) regions: &'a [DamageRegion],
    pub(crate) tiles: Tiles<'a>,
    /// The pixels under the scene.
    pub(crate) background: u32,
    /// The order of the display's subpixels.
    pub(crate) is_bgr: bool,
}

impl Frame<'_> {
    /// Draws on a thread for each of `painters`, the first of which is this one, until all rows
    /// are done.
    pub(crate) fn draw(&self, painters: &mut [Painter], canvas: Canvas<'_>, rows: usize) {
        let bands = Mutex::new(canvas.split(rows));
        at_once(painters, |painter| {
            let next = || bands.lock().unwrap_or_else(PoisonError::into_inner).next();
            while let Some(mut band) = next() {
                painter.draw(self, &mut band);
            }
        });
    }
}

/// Calls `work` for each of `workers` at the same time, for the first one on this thread. Returns
/// when all are done, and panics if one of them did.
fn at_once<T: Send>(workers: &mut [T], work: impl Fn(&mut T) + Sync) {
    let Some((own, others)) = workers.split_first_mut() else {
        return;
    };
    let work = &work;
    thread::scope(|scope| {
        for worker in others {
            let thread = thread::Builder::new().name("CpuRenderer".into());
            // If a thread can't be started, the others draw its bands.
            if thread.spawn_scoped(scope, move || work(worker)).is_err() {
                break;
            }
        }
        work(own);
    });
}

/// The primitives of a scene in the order they are drawn, without those that need a GPU.
#[derive(Default)]
pub(crate) struct Batches<'a>(Vec<Batch<'a>>);

struct Batch<'a> {
    /// No other rows show any of the primitives.
    rows: Range<i32>,
    primitives: Primitives<'a>,
}

#[derive(Clone, Copy)]
enum Primitives<'a> {
    Shadows(&'a [Shadow]),
    Quads(&'a [Quad]),
    Paths(&'a [PaintedPath]),
    Underlines(&'a [Underline]),
    MonochromeSprites(&'a [MonochromeSprite]),
    SubpixelSprites(&'a [SubpixelSprite]),
    PolychromeSprites(&'a [PolychromeSprite]),
}

impl<'a> Batches<'a> {
    pub(crate) fn new(scene: &'a Scene) -> Self {
        let mut batches = Self::default();
        for batch in scene.batches() {
            match batch {
                PrimitiveBatch::Shadows(range) => {
                    let shadows = &scene.shadows[range];
                    batches.push(shadows, Primitives::Shadows, |shadow| shadow.bounds);
                }
                PrimitiveBatch::Quads(range) => {
                    let quads = &scene.quads[range];
                    batches.push(quads, Primitives::Quads, |quad| quad.bounds);
                }
                PrimitiveBatch::Paths(range) => {
                    let paths = &scene.paths[range];
                    batches.push(paths, Primitives::Paths, |path| path.bounds());
                }
                PrimitiveBatch::Underlines(range) => {
                    let underlines = &scene.underlines[range];
                    batches.push(underlines, Primitives::Underlines, |line| line.bounds);
                }
                PrimitiveBatch::MonochromeSprites { range, .. } => {
                    let sprites = &scene.monochrome_sprites[range];
                    batches.push(sprites, Primitives::MonochromeSprites, |sprite| {
                        transformed_bounds(&sprite.transformation, sprite.bounds)
                    });
                }
                PrimitiveBatch::SubpixelSprites { range, .. } => {
                    let sprites = &scene.subpixel_sprites[range];
                    batches.push(sprites, Primitives::SubpixelSprites, |sprite| {
                        transformed_bounds(&sprite.transformation, sprite.bounds)
                    });
                }
                PrimitiveBatch::PolychromeSprites { range, .. } => {
                    let sprites = &scene.polychrome_sprites[range];
                    batches.push(sprites, Primitives::PolychromeSprites, |sprite| {
                        sprite.bounds
                    });
                }
                #[cfg(gpui_custom_passes)]
                PrimitiveBatch::Customs(_) => {}
                // Only macOS has surfaces and composes native views.
                PrimitiveBatch::Surfaces(_) | PrimitiveBatch::NativeViews(_) => {}
            }
        }
        batches
    }

    fn push<T>(
        &mut self,
        primitives: &'a [T],
        kind: fn(&'a [T]) -> Primitives<'a>,
        bounds: impl Fn(&T) -> Bounds<ScaledPixels>,
    ) {
        for primitives in primitives.chunks(CHUNK) {
            let (mut top, mut bottom) = (f32::MAX, f32::MIN);
            for bounds in primitives.iter().map(&bounds) {
                let (first, last) = (bounds.top().as_f32(), bounds.bottom().as_f32());
                top = if first < top { first } else { top };
                bottom = if last > bottom { last } else { bottom };
            }
            self.0.push(Batch {
                rows: first_center(top)..first_center(bottom),
                primitives: kind(primitives),
            });
        }
    }

    /// Finds the last opaque, unbordered, sharp-cornered quad that overwrites every pixel of
    /// `area`, so that the background and everything under the quad can be left out.
    pub(crate) fn last_opaque_cover(&self, area: DamageRegion) -> Option<(usize, usize)> {
        self.0.iter().enumerate().rev().find_map(|(index, batch)| {
            let Primitives::Quads(quads) = batch.primitives else {
                return None;
            };
            if batch.rows.start > area.top || batch.rows.end < area.bottom {
                return None;
            }
            let quad = quads.iter().rposition(|quad| covers_opaquely(quad, area))?;
            Some((index, quad))
        })
    }

    /// Finds the last opaque quads that go through all rows of `part`, such as the sidebar and the
    /// other panels of a window. The window itself is behind them, and most of it isn't visible.
    pub(crate) fn panels(&self, part: DamageRegion) -> Panels {
        if pixels(&part) < PANEL {
            return Panels::default();
        }
        let quads = self.0.iter().enumerate().rev().flat_map(|(index, batch)| {
            let quads = match batch.primitives {
                Primitives::Quads(quads)
                    if batch.rows.start <= part.top && batch.rows.end >= part.bottom =>
                {
                    quads
                }
                _ => &[],
            };
            let quads = quads.iter().enumerate().rev();
            quads.map(move |(quad_index, quad)| ((index, quad_index), quad))
        });
        let panels = quads.filter_map(|(index, quad)| {
            let area = covered(&quad.bounds, &quad.content_mask, part);
            let is_panel = (area.top, area.bottom) == (part.top, part.bottom)
                && pixels(&area) >= PANEL
                && covers_opaquely(quad, area);
            is_panel.then_some((index, area.left..area.right))
        });
        Panels(panels.take(PANELS).collect())
    }
}

/// Opaque quads that go through all rows of a band, with their columns.
#[derive(Default)]
pub(crate) struct Panels(SmallVec<[((usize, usize), Range<i32>); PANELS]>);

impl Panels {
    /// The parts of `area` where no panel hides the primitive at `index`, or what is behind the
    /// first one.
    pub(crate) fn in_front_of(
        &self,
        index: Option<(usize, usize)>,
        area: DamageRegion,
    ) -> impl Iterator<Item = DamageRegion> {
        let hides = move |(panel, _): &&((usize, usize), Range<i32>)| Some(*panel) > index;
        let mut left = area.left;
        std::iter::from_fn(move || {
            while let Some((_, columns)) =
                self.0.iter().filter(hides).find(|(_, c)| c.contains(&left))
            {
                left = columns.end;
            }
            if left >= area.right {
                return None;
            }
            let starts = self
                .0
                .iter()
                .filter(hides)
                .map(|(_, columns)| columns.start);
            let right = starts
                .filter(|start| *start > left)
                .fold(area.right, i32::min);
            let part = DamageRegion {
                left,
                right,
                ..area
            };
            left = right;
            Some(part)
        })
    }
}

fn covers_opaquely(quad: &Quad, area: DamageRegion) -> bool {
    if quad.border_widths != Edges::default() || quad.corner_radii != Corners::default() {
        return false;
    }
    let is_opaque = match quad.background.kind() {
        BackgroundKind::Solid(color) => color.a >= 1.0,
        BackgroundKind::LinearGradient { stops, .. } => {
            // Pixels whose centers are on its left or upper edge are only half covered.
            let origin = quad.bounds.origin;
            stops.iter().all(|stop| stop.color.a >= 1.0)
                && origin.x.as_f32() <= area.left as f32
                && origin.y.as_f32() <= area.top as f32
        }
        BackgroundKind::PatternSlash { .. } | BackgroundKind::Checkerboard { .. } => false,
    };
    is_opaque && covered(&quad.bounds, &quad.content_mask, area) == area
}

/// A box or an image that hides everything behind it.
struct Cover {
    batch: usize,
    index: usize,
    /// The pixels that it hides.
    inside: DamageRegion,
}

/// What is left of `area` without the pixels that `covers` hide.
fn without_covers<'a>(
    area: DamageRegion,
    covers: impl Iterator<Item = &'a Cover>,
) -> Vec<DamageRegion> {
    let mut parts = vec![area];
    for cover in covers {
        let mut at = 0;
        while at < parts.len() && parts.len() < MOST_PARTS {
            let hidden = parts[at].intersect(cover.inside);
            if hidden.is_empty() || pixels(&hidden) < COVERED {
                at += 1;
                continue;
            }
            let part = parts.swap_remove(at);
            let around = around(part, hidden).into_iter();
            parts.extend(around.filter(|part| !part.is_empty()));
        }
    }
    parts
}

/// What a thread draws with, kept from frame to frame for its caches.
#[derive(Default)]
pub(crate) struct Painter {
    glyphs: Glyphs,
    shapes: Shapes,
    strips: Strips,
    ramps: Ramps,
    shadows: Shadows,
    paths: Paths,
}

/// What is left of `part` above, below and on both sides of `inside`.
fn around(part: DamageRegion, inside: DamageRegion) -> [DamageRegion; 4] {
    let DamageRegion { top, bottom, .. } = inside;
    let [mut above, mut below, mut left, mut right] = [part; 4];
    (above.bottom, below.top) = (top, bottom);
    (left.top, left.right, left.bottom) = (top, inside.left, bottom);
    (right.top, right.left, right.bottom) = (top, inside.right, bottom);
    [above, below, left, right]
}

impl Painter {
    /// Draws the rows of `frame` that `canvas` has.
    fn draw(&mut self, frame: &Frame<'_>, canvas: &mut Canvas<'_>) {
        for &region in frame.regions {
            let part = canvas.cut(region);
            if part.is_empty() {
                continue;
            }
            let cover = frame.batches.last_opaque_cover(part);
            match self.opaque_image(frame, part) {
                Some((image, inside)) if cover < Some(image) => {
                    for part in around(part, inside) {
                        if !part.is_empty() {
                            let cover = frame.batches.last_opaque_cover(part);
                            self.draw_part(frame, &mut canvas.limited(part), region, part, cover);
                        }
                    }
                    let canvas = &mut canvas.limited(inside);
                    self.draw_part(frame, canvas, region, inside, Some(image));
                }
                _ => self.draw_part(frame, canvas, region, part, cover),
            }
        }
    }

    /// Finds an opaque image that hides everything behind it in most of `part`, such as the next
    /// frame of a video, and where it does. The scene still has what is behind the image, because
    /// only the atlas knows that it is opaque.
    pub(crate) fn opaque_image(
        &mut self,
        frame: &Frame<'_>,
        part: DamageRegion,
    ) -> Option<((usize, usize), DamageRegion)> {
        let mut most = HIDDEN.max(pixels(&part) / 2);
        if pixels(&part) < most {
            return None;
        }
        let mut largest = None;
        for (index, batch) in frame.batches.0.iter().enumerate() {
            let Primitives::PolychromeSprites(sprites) = batch.primitives else {
                continue;
            };
            if batch.rows.start >= part.bottom || batch.rows.end <= part.top {
                continue;
            }
            for (sprite_index, sprite) in sprites.iter().enumerate() {
                let hidden = image::opaque_part(sprite, frame.tiles, &mut self.shapes, part);
                if let Some(hidden) = hidden
                    && !hidden.is_empty()
                    && pixels(&hidden) >= most
                {
                    most = pixels(&hidden);
                    largest = Some(((index, sprite_index), hidden));
                }
            }
        }
        largest
    }

    /// Finds what hides a part of the quad or image at `place`, or of what is drawn after it.
    fn covers(
        &mut self,
        frame: &Frame<'_>,
        place: (usize, usize),
        part: DamageRegion,
    ) -> Vec<Cover> {
        let mut covers = Vec::new();
        for (number, batch) in frame.batches.0.iter().enumerate().skip(place.0) {
            if covers.len() >= MOST_COVERS {
                break;
            }
            if batch.rows.start >= part.bottom || batch.rows.end <= part.top {
                continue;
            }
            let mut add = |index, inside: Option<DamageRegion>| {
                if let Some(inside) = inside
                    && (number, index) > place
                    && !inside.is_empty()
                    && pixels(&inside) >= COVERED
                {
                    covers.push(Cover {
                        batch: number,
                        index,
                        inside,
                    });
                }
            };
            match batch.primitives {
                Primitives::Quads(quads) => {
                    for (index, quad) in quads.iter().enumerate() {
                        add(index, quad::opaque_part(quad, part));
                    }
                }
                Primitives::PolychromeSprites(sprites) => {
                    for (index, sprite) in sprites.iter().enumerate() {
                        if image::is_large(sprite, COVERED) {
                            let shapes = &mut self.shapes;
                            add(index, image::opaque_part(sprite, frame.tiles, shapes, part));
                        }
                    }
                }
                Primitives::Shadows(_)
                | Primitives::Paths(_)
                | Primitives::Underlines(_)
                | Primitives::MonochromeSprites(_)
                | Primitives::SubpixelSprites(_) => {}
            }
        }
        covers
    }

    /// The parts of `area` where the quad or image at `place` shows. `covers` are looked for when
    /// the first large one needs them, because most frames have none.
    fn visible(
        &mut self,
        frame: &Frame<'_>,
        covers: &mut Option<Vec<Cover>>,
        place: (usize, usize),
        area: DamageRegion,
        part: DamageRegion,
    ) -> Vec<DamageRegion> {
        if area.is_empty() || pixels(&area) < COSTLY {
            return vec![area];
        }
        let covers = covers.get_or_insert_with(|| self.covers(frame, place, part));
        let is_later = |cover: &&Cover| (cover.batch, cover.index) > place;
        without_covers(area, covers.iter().filter(is_later))
    }

    /// Draws a part of the rows of `region` that `canvas` has. `cover` hides everything behind it
    /// in this part.
    fn draw_part(
        &mut self,
        frame: &Frame<'_>,
        canvas: &mut Canvas<'_>,
        region: DamageRegion,
        part: DamageRegion,
        cover: Option<(usize, usize)>,
    ) {
        let panels = frame.batches.panels(part);
        if cover.is_none() {
            for part in panels.in_front_of(None, part) {
                for (_, row) in canvas.rows(part) {
                    row.fill(frame.background);
                }
            }
        }
        let mut covers = None;
        let (first_batch, mut first) = cover.unwrap_or_default();
        for (number, batch) in frame.batches.0.iter().enumerate().skip(first_batch) {
            if batch.rows.start >= part.bottom || batch.rows.end <= part.top {
                continue;
            }
            match batch.primitives {
                Primitives::Shadows(shadows) => {
                    for shadow in shadows {
                        self.shadows.draw(shadow, &mut self.shapes, canvas, part);
                    }
                }
                // Quads and paths get the whole region, whose first row their patterns start at.
                Primitives::Quads(quads) => {
                    let first = std::mem::take(&mut first);
                    for (index, quad) in quads.iter().enumerate().skip(first) {
                        let place = (number, index);
                        if quad.background.as_solid().is_none() {
                            let area = covered(&quad.bounds, &quad.content_mask, part);
                            for area in self.visible(frame, &mut covers, place, area, part) {
                                quad::draw(
                                    quad,
                                    &mut self.shapes,
                                    &mut self.strips,
                                    &mut self.ramps,
                                    &mut canvas.limited(area),
                                    region,
                                );
                            }
                            continue;
                        }
                        let mut draw = |canvas: &mut Canvas<'_>| {
                            quad::draw(
                                quad,
                                &mut self.shapes,
                                &mut self.strips,
                                &mut self.ramps,
                                canvas,
                                region,
                            );
                        };
                        if quad::is_plain(quad) {
                            for part in panels.in_front_of(Some(place), part) {
                                draw(&mut canvas.limited(part));
                            }
                        } else {
                            draw(canvas);
                        }
                    }
                }
                Primitives::Paths(paths) => {
                    for path in paths {
                        self.paths
                            .draw(path, &mut self.strips, &mut self.ramps, canvas, region);
                    }
                }
                Primitives::Underlines(underlines) => {
                    for underline in underlines {
                        underline::draw(underline, canvas, part);
                    }
                }
                Primitives::MonochromeSprites(sprites) => {
                    let glyphs = &mut self.glyphs;
                    for sprite in sprites {
                        glyphs.draw_monochrome(sprite, frame.tiles, canvas, part);
                    }
                }
                Primitives::SubpixelSprites(sprites) => {
                    let glyphs = &mut self.glyphs;
                    for sprite in sprites {
                        glyphs.draw_subpixel(sprite, frame.is_bgr, frame.tiles, canvas, part);
                    }
                }
                Primitives::PolychromeSprites(sprites) => {
                    let first = std::mem::take(&mut first);
                    for (index, sprite) in sprites.iter().enumerate().skip(first) {
                        if image::is_large(sprite, COSTLY) {
                            let area = covered(&sprite.bounds, &sprite.content_mask, part);
                            let place = (number, index);
                            for area in self.visible(frame, &mut covers, place, area, part) {
                                image::draw(sprite, frame.tiles, &mut self.shapes, canvas, area);
                            }
                            continue;
                        }
                        image::draw(sprite, frame.tiles, &mut self.shapes, canvas, part);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn every_worker_has_a_thread_of_its_own() {
        let mut threads = [None; 3];
        at_once(&mut threads, |thread| {
            *thread = Some(thread::current().id())
        });
        assert_eq!(threads[0], Some(thread::current().id()));
        assert!(threads.iter().all(Option::is_some));
        assert_eq!(HashSet::from(threads).len(), 3);
    }

    #[test]
    fn only_large_frames_are_drawn_on_several_threads() {
        let region = |left, width, height| DamageRegion {
            left,
            top: 0,
            right: left + width,
            bottom: height,
        };
        let all = thread::available_parallelism().map_or(1, |threads| threads.get().min(4));
        let threads = |regions: &[DamageRegion]| Plan::new(regions).threads;
        assert_eq!(threads(&[region(0, 500, 500)]), 1);
        assert_eq!(threads(&[region(0, 640, 480)]), all);
        assert_eq!(threads(&[region(0, 500, 500), region(500, 500, 500)]), all);
    }
}
