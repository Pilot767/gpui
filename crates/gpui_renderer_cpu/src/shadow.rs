use std::{ops::Range, sync::Arc};

use crate::DamageRegion;
use crate::corner::CornerCurve;
use gpui::Shadow;

use crate::{
    Canvas,
    blend::{self, Color, Wash, upper_half},
    cache::{Cache, Key},
    corner::{Cover, StraightEdges},
    paint::BackgroundPaint,
    renderer::covered,
    shape::{Middle, Row, Shape, Shapes, Side, ceil, floor},
};

/// Draws shadows, and remembers the corners of blurred boxes.
#[derive(Default)]
pub(crate) struct Shadows {
    corners: BlurredCorners,
    /// Memory for the strengths in a row, where `u16::MAX` is the full color of the shadow.
    strengths: Vec<u16>,
}

type BlurredCorners = Cache<Arc<BlurredCorner>, 7, 64>;

/// What an inset shadow leaves out.
enum Hole {
    Sharp(Shape),
    Blurred(BlurredBox),
}

impl Shadows {
    pub(crate) fn draw(
        &mut self,
        shadow: &Shadow,
        shapes: &mut Shapes,
        canvas: &mut Canvas<'_>,
        region: DamageRegion,
    ) {
        let area = covered(&shadow.bounds, &shadow.content_mask, region);
        let color = blend::color(shadow.color);
        if area.is_empty() || color[3] == 0.0 {
            return;
        }
        let is_blurred = shadow.blur_radius.as_f32() != 0.0;
        let is_inset = shadow.inset.as_bool();
        let curve = crate::corner::curve!(shadow);
        let mut shape = |bounds, radii| shapes.get(bounds, radii, curve, StraightEdges::Soft, None);
        if !is_blurred && !is_inset {
            let shape = shape(&shadow.shape_bounds, &shadow.shape_corner_radii);
            shape.fill(&mut BackgroundPaint::solid(shadow.color), canvas, area);
            return;
        }
        self.strengths.resize((area.right - area.left) as usize, 0);
        if !is_inset {
            let blurred = BlurredBox::new(shadow, &mut self.corners);
            blurred.fill(color, &mut self.strengths, canvas, area);
            return;
        }
        let hole = if is_blurred {
            Hole::Blurred(BlurredBox::new(shadow, &mut self.corners))
        } else {
            Hole::Sharp(shape(&shadow.shape_bounds, &shadow.shape_corner_radii))
        };
        let element = shape(&shadow.bounds, &shadow.corner_radii);
        hole.fill_around(&element, color, &mut self.strengths, canvas, area);
    }
}

impl Hole {
    /// Fills what the hole leaves of `element`.
    fn fill_around(
        &self,
        element: &Shape,
        color: Color,
        strengths: &mut [u16],
        canvas: &mut Canvas<'_>,
        area: DamageRegion,
    ) {
        for y in area.top..area.bottom {
            match self {
                Self::Sharp(hole) => {
                    strengths.fill(u16::MAX);
                    weaken(strengths, hole, &area, y, |cover| 1.0 - cover);
                }
                Self::Blurred(hole) => {
                    hole.write_row(y, &area, strengths);
                    for strength in &mut *strengths {
                        *strength = !*strength;
                    }
                }
            }
            weaken(strengths, element, &area, y, |cover| cover);
            blend_strengths(canvas.pixels_from(area.left, y), color, strengths);
        }
    }
}

/// Multiplies strengths by a factor that depends on how much of each pixel `shape` covers.
fn weaken(
    strengths: &mut [u16],
    shape: &Shape,
    area: &DamageRegion,
    y: i32,
    factor: impl Fn(f32) -> f32,
) {
    let from = |x: i32| (x - area.left) as usize;
    let weaken = |strength: &mut u16, cover: f32| {
        *strength = (f32::from(*strength) * factor(cover)) as u16;
    };
    let Row { sides, middles } = shape.row(y, area);
    let [left, right] = &sides;
    let nothing = |columns| Middle {
        columns,
        cover: Cover::default(),
    };
    let outside = [
        nothing(area.left..left.x),
        nothing(right.x + right.whole.len() as i32..area.right),
    ];
    for Middle { columns, cover } in middles.into_iter().chain(outside) {
        if factor(cover.whole) != 1.0 {
            for strength in &mut strengths[from(columns.start)..from(columns.end)] {
                weaken(strength, cover.whole);
            }
        }
    }
    for Side { x, whole, .. } in sides {
        for (strength, cover) in strengths[from(x)..].iter_mut().zip(whole) {
            weaken(strength, *cover);
        }
    }
}

/// Blends `color` over a row, and replaces the strengths by the weights for that.
fn blend_strengths(pixels: &mut [u32], color: Color, strengths: &mut [u16]) {
    let alpha = blend::weight(color[3]);
    for strength in &mut *strengths {
        *strength = upper_half(*strength, alpha);
    }
    blend::blend_smooth_mask(pixels, color, strengths);
}

/// Raph Levien's approximation of a blurred box with rounded corners. See
/// `prepare_blurred_rounded_rect` in the shaders of `gpui_renderer_wgpu`.
struct BlurredBox {
    /// The left and the right corner at the top, and those at the bottom.
    corners: [[PlacedCorner; 2]; 2],
    /// The first column of the right half and the first row of the bottom half.
    middle: [i32; 2],
}

/// A corner on the pixel grid.
struct PlacedCorner {
    corner: Arc<BlurredCorner>,
    /// The first column and row, seen from the middle of the box, where the corner bends.
    bend: [i32; 2],
}

/// The strengths around a corner. All corners are mirrored to the bottom right.
///
/// Where the corner bends, the strength depends on both coordinates of a pixel. In front of that,
/// it depends on the one that is closer to the edge.
struct BlurredCorner {
    shape: BlurredCornerShape,
    /// How many pixels in front of the bend the strength still changes.
    inner: i32,
    /// How many columns and rows the bend has until nothing is left of the shadow.
    outer: i32,
    /// The strengths next to a straight edge, from `inner` pixels in front of the bend on.
    straight: Vec<u16>,
    /// The strengths in the bend, row by row.
    bent: Vec<u16>,
}

/// A bend with more columns than this keeps no strengths. They would take megabytes for each
/// corner, or gigabytes if an app zooms in, and most of such a bend is outside the window.
const MAX_KEPT_COLUMNS: i32 = 1024;

/// Everything that the strengths around a corner depend on.
#[derive(Clone, Copy)]
struct BlurredCornerShape {
    /// How far from the edges the corner begins to bend, which the blur makes more.
    radius: f32,
    exponent: f32,
    peak: f32,
    inverse_scale: f32,
    /// The length of the box's shorter side.
    min_edge: f32,
    /// How far the centers of the first column and row are inside the bend.
    offset: [f32; 2],
}

impl BlurredBox {
    fn new(shadow: &Shadow, corners: &mut BlurredCorners) -> Self {
        let scale = (shadow.blur_radius.as_f32() * std::f32::consts::SQRT_2).max(1e-6);
        let inverse_scale = 1.0 / scale;
        let bounds = shadow.shape_bounds;
        let origin = [bounds.origin.x.as_f32(), bounds.origin.y.as_f32()];
        let size = [bounds.size.width.as_f32(), bounds.size.height.as_f32()];
        let min_edge = size[0].min(size[1]);
        let falloff = size.map(|length| (-(0.5 * inverse_scale * length).powi(2)).exp());
        let delta = 1.25 * scale * (falloff[0] - falloff[1]);
        let adjusted_size = [size[0] + delta.min(0.0), size[1] - delta.max(0.0)];
        let longest = adjusted_size[0].max(adjusted_size[1]);
        let center: [f32; 2] = std::array::from_fn(|axis| origin[axis] + size[axis] / 2.0);
        let (bend, round) = match crate::corner::curve!(shadow) {
            CornerCurve::Circular => (1.0, 1.0),
            CornerCurve::Continuous => (0.955, 1.3),
        };
        let mut place = |radius: f32, is_right: bool, is_bottom: bool| {
            let widen = |radius: f32, blur: f32| {
                let blur = blur * scale;
                (radius * radius + blur * blur).sqrt().min(0.5 * min_edge)
            };
            let widened = widen(radius * round, 2.0);
            // The first pixel past the line where the bend begins, and how far past it is.
            let first = |axis: usize, is_after_middle: bool| {
                let from_center = 0.5 * adjusted_size[axis] - widened;
                let (first, offset) = if is_after_middle {
                    let line = center[axis] + from_center;
                    let first = floor(line - 0.5) + 1;
                    (first, first as f32 + 0.5 - line)
                } else {
                    let line = center[axis] - from_center;
                    let first = ceil(line - 0.5) - 1;
                    (first, line - first as f32 - 0.5)
                };
                // Rounded so that the four corners of a box on whole pixels are the same.
                (first, (offset * 1024.0).round() / 1024.0)
            };
            let (column, offset_x) = first(0, is_right);
            let (row, offset_y) = first(1, is_bottom);
            let shape = BlurredCornerShape {
                radius: widened,
                exponent: 2.0 * widened / widen(radius * bend, 1.15),
                peak: 0.5 * erf(inverse_scale * 0.5 * (longest - 0.5 * radius)),
                inverse_scale,
                // Past this, the opposite edge is too far away to make a difference.
                min_edge: min_edge.min(6.0 * scale),
                offset: [offset_x, offset_y],
            };
            let corner = corners.get(shape.key(), || Arc::new(BlurredCorner::new(shape)));
            PlacedCorner {
                corner: corner.clone(),
                bend: [column, row],
            }
        };
        let radii = shadow.shape_corner_radii.map(|radius| radius.as_f32());
        Self {
            corners: [
                [
                    place(radii.top_left, false, false),
                    place(radii.top_right, true, false),
                ],
                [
                    place(radii.bottom_left, false, true),
                    place(radii.bottom_right, true, true),
                ],
            ],
            middle: center.map(|position| ceil(position - 0.5)),
        }
    }

    fn fill(
        &self,
        color: Color,
        strengths: &mut [u16],
        canvas: &mut Canvas<'_>,
        area: DamageRegion,
    ) {
        let [b, g, r, alpha] = color;
        for y in area.top..area.bottom {
            let alike = self.write_row(y, &area, strengths);
            let pixels = &mut canvas.pixels_from(area.left, y)[..strengths.len()];
            if let Some(&strength) = strengths[alike.clone()].first() {
                let alpha = f32::from(strength) / f32::from(u16::MAX) * alpha;
                Wash::new([b, g, r, alpha]).blend(&mut pixels[alike.clone()]);
            }
            for side in [0..alike.start, alike.end..strengths.len()] {
                blend_strengths(&mut pixels[side.clone()], color, &mut strengths[side]);
            }
        }
    }

    /// Writes the strengths of a row between the left and the right edge of `area`. Returns which
    /// of them, around the middle of the box, are all the same.
    fn write_row(&self, y: i32, area: &DamageRegion, strengths: &mut [u16]) -> Range<usize> {
        let is_bottom = y >= self.middle[1];
        let [left, right] = &self.corners[usize::from(is_bottom)];
        let row = |corner: &PlacedCorner| {
            if is_bottom {
                y - corner.bend[1]
            } else {
                corner.bend[1] - y
            }
        };
        let middle = self.middle[0].clamp(area.left, area.right);
        let first = (middle - area.left) as usize;
        let (left_half, right_half) = strengths.split_at_mut(first);
        let column = left.bend[0] - (middle - 1);
        let alike_on_left = left.corner.write_row(row(left), column, left_half);
        left_half.reverse();
        let column = middle - right.bend[0];
        let alike_on_right = right.corner.write_row(row(right), column, right_half);
        match (left_half.last(), right_half.first()) {
            (Some(left), Some(right)) if left != right => first..first,
            _ => first - alike_on_left..first + alike_on_right,
        }
    }
}

impl BlurredCorner {
    fn new(shape: BlurredCornerShape) -> Self {
        // Further from the edge than this, a pixel is less than 1/1000 away from the full
        // strength or from none.
        let reach = 2.5 / shape.inverse_scale;
        let inner = (reach.min(0.5 * shape.min_edge) - shape.radius).max(0.0) as i32 + 2;
        let outer = (shape.radius + reach) as i32 + 1;
        if outer > MAX_KEPT_COLUMNS {
            return Self {
                shape,
                inner,
                outer,
                straight: Vec::new(),
                bent: Vec::new(),
            };
        }
        let bent = if shape.exponent == 2.0 {
            let squares = |offset: f32| {
                (0..outer).map(move |pixel| {
                    let distance = offset + pixel as f32;
                    distance * distance
                })
            };
            let across = squares(shape.offset[0]).collect::<Vec<_>>();
            squares(shape.offset[1])
                .flat_map(|down| across.iter().map(move |across| across + down))
                .map(|sum| shape.strength(sum.sqrt()))
                .collect()
        } else {
            let powers = |offset: f32| {
                (0..outer).map(move |pixel| (offset + pixel as f32).powf(shape.exponent))
            };
            let across = powers(shape.offset[0]).collect::<Vec<_>>();
            let inv_exponent = 1.0 / shape.exponent;
            powers(shape.offset[1])
                .flat_map(|down| across.iter().map(move |across| across + down))
                .map(|sum| shape.strength(sum.powf(inv_exponent)))
                .collect()
        };
        let straight = (-inner..outer)
            .map(|column| shape.strength(shape.offset[0] + column as f32))
            .collect();
        Self {
            shape,
            inner,
            outer,
            straight,
            bent,
        }
    }

    /// Writes the strengths of pixels in a row, from the middle of the box outward. `row` and
    /// `column` say where the first one is, counted from the first pixel in the bend. Returns how
    /// many are the same as the first, because the edge above or below is closer to them.
    fn write_row(&self, row: i32, column: i32, strengths: &mut [u16]) -> usize {
        if row >= self.outer {
            strengths.fill(0);
            return strengths.len();
        }
        let [offset_x, offset_y] = self.shape.offset;
        let distance = offset_y + row as f32;
        // The first column where the strength changes. It does until `outer`.
        let start = if row >= 0 {
            0
        } else {
            (floor(distance - offset_x) + 1).max(-self.inner)
        };
        let alike = ((start - column).max(0) as usize).min(strengths.len());
        let (same, rest) = strengths.split_at_mut(alike);
        same.fill(self.shape.strength(distance));
        let first = column.max(start);
        let changing = (self.outer - first).max(0) as usize;
        let (inside, outside) = rest.split_at_mut(changing.min(rest.len()));
        outside.fill(0);
        if self.straight.is_empty() {
            self.shape.compute_row(row, first, inside);
        } else if !inside.is_empty() {
            let kept = if row >= 0 {
                &self.bent[(row * self.outer + first) as usize..]
            } else {
                &self.straight[(first + self.inner) as usize..]
            };
            inside.copy_from_slice(&kept[..inside.len()]);
        }
        alike
    }
}

impl BlurredCornerShape {
    /// The bits of all fields.
    fn key(&self) -> Key<7> {
        let Self {
            radius,
            exponent,
            peak,
            inverse_scale,
            min_edge,
            offset: [offset_x, offset_y],
        } = *self;
        [
            radius,
            exponent,
            peak,
            inverse_scale,
            min_edge,
            offset_x,
            offset_y,
        ]
        .map(f32::to_bits)
    }

    /// Writes the strengths of a row from `column` on, like the ones that a corner keeps.
    fn compute_row(&self, row: i32, column: i32, strengths: &mut [u16]) {
        let [offset_x, offset_y] = self.offset;
        let columns = (column..).map(|column| offset_x + column as f32);
        let strengths = strengths.iter_mut().zip(columns);
        if row < 0 {
            for (strength, across) in strengths {
                *strength = self.strength(across);
            }
            return;
        }
        let down = offset_y + row as f32;
        if self.exponent == 2.0 {
            let down = down * down;
            for (strength, across) in strengths {
                *strength = self.strength((across * across + down).sqrt());
            }
        } else {
            let down = down.powf(self.exponent);
            let inv_exponent = 1.0 / self.exponent;
            for (strength, across) in strengths {
                let sum = across.powf(self.exponent) + down;
                *strength = self.strength(sum.powf(inv_exponent));
            }
        }
    }

    /// The strength at a distance from the lines where the corner begins to bend.
    fn strength(&self, distance: f32) -> u16 {
        // No pixel is further inside than the middle of the box.
        let distance = (distance - self.radius).max(-0.5 * self.min_edge);
        let strength = self.peak
            * (erf(self.inverse_scale * (self.min_edge + distance))
                - erf(self.inverse_scale * distance));
        (strength.clamp(0.0, 1.0) * f32::from(u16::MAX) + 0.5) as u16
    }
}

/// Approximates the error function.
fn erf(x: f32) -> f32 {
    let x = x.clamp(-10.0, 10.0) * std::f32::consts::FRAC_2_SQRT_PI;
    let square = x * x;
    let y = x + (0.24295 + (0.03395 + 0.0104 * square) * square) * (x * square);
    y / (1.0 + y * y).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computed_strengths_match_the_kept_ones() {
        for exponent in [2.0, 2.7] {
            let corner = BlurredCorner::new(BlurredCornerShape {
                radius: 40.0,
                exponent,
                peak: 0.5,
                inverse_scale: 0.1,
                min_edge: 90.0,
                offset: [0.25, 0.75],
            });
            let computing = BlurredCorner {
                straight: Vec::new(),
                bent: Vec::new(),
                ..corner
            };
            let outer = corner.outer;
            assert_eq!(corner.bent.len(), (outer * outer) as usize);
            for row in -50..outer + 2 {
                for column in [-60, -3, 0, 7, outer - 1, outer + 5] {
                    let write = |corner: &BlurredCorner| {
                        let mut strengths = [1; 160];
                        let alike = corner.write_row(row, column, &mut strengths);
                        (alike, strengths)
                    };
                    assert!(
                        write(&computing) == write(&corner),
                        "row {row} from column {column} differs with exponent {exponent}"
                    );
                }
            }
        }
    }
}
