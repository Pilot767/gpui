use std::f32::consts::FRAC_PI_2;

use crate::DamageRegion;
use gpui::{BackgroundKind, BorderStyle, Bounds, Corners, Edges, Quad};

use crate::{
    Canvas,
    blend::{self, Channels, Color, Wash, with_four},
    corner::{CornerCurve, Cover, StraightEdges, inner_edge, is_opposite_deeper},
    frame::COVERED,
    gradient::Ramps,
    paint::{BackgroundPaint, Paint, Strips},
    renderer::covered,
    shape::{Middle, Row, Shape, Shapes, Side, ceil, floor},
};

/// Whether a quad draws the same color over all of its pixels.
pub(crate) fn is_plain(quad: &Quad) -> bool {
    quad.border_widths == Edges::default()
        && quad.corner_radii == Corners::default()
        && quad.background.as_solid().is_some()
}

pub(crate) fn draw(
    quad: &Quad,
    shapes: &mut Shapes,
    strips: &mut Strips,
    ramps: &mut Ramps,
    canvas: &mut Canvas<'_>,
    region: DamageRegion,
) {
    let whole = covered(&quad.bounds, &quad.content_mask, region);
    let area = canvas.cut(whole);
    if area.is_empty() {
        return;
    }
    if is_plain(quad)
        && let Some(color) = quad.background.as_solid()
    {
        let wash = Wash::new(blend::color(color));
        for (_, row) in canvas.rows(area) {
            wash.blend(row);
        }
        return;
    }
    let has_border = quad.border_widths != Edges::default();
    let shape = shapes.get(
        &quad.bounds,
        &quad.corner_radii,
        crate::corner::curve!(quad),
        StraightEdges::Hard,
        has_border.then_some(&quad.border_widths),
    );
    let mut paint = BackgroundPaint::new(&quad.background, &quad.bounds, whole, strips, ramps);
    if has_border {
        Frame::new(quad, shape).draw(&mut paint, canvas, area);
    } else {
        shape.fill(&mut paint, canvas, area);
    }
}

/// The part of `region` where nothing behind the box shows, without its edges and corners.
pub(crate) fn opaque_part(quad: &Quad, region: DamageRegion) -> Option<DamageRegion> {
    let Bounds { origin, size } = &quad.bounds;
    if size.width.as_f32() * size.height.as_f32() < COVERED as f32 {
        return None;
    }
    let is_opaque = match quad.background.kind() {
        BackgroundKind::Solid(color) => color.a >= 1.0,
        BackgroundKind::LinearGradient { stops, .. } => {
            stops.iter().all(|stop| stop.color.a >= 1.0)
        }
        BackgroundKind::PatternSlash { .. } | BackgroundKind::Checkerboard { .. } => false,
    };
    if !is_opaque {
        return None;
    }
    let radii = quad.corner_radii.map(|radius| radius.as_f32());
    let radius = (radii.top_left.max(radii.top_right))
        .max(radii.bottom_right.max(radii.bottom_left))
        .max(0.0);
    let corner = match crate::corner::curve!(quad) {
        // A square in a circle leaves 1 - 1 / √2 of the radius on each side.
        CornerCurve::Circular => 0.3 * radius,
        CornerCurve::Continuous => radius,
    };
    let edge = corner + 1.0;
    let inside = DamageRegion {
        left: ceil(origin.x.as_f32() + edge),
        top: ceil(origin.y.as_f32() + edge),
        right: floor(origin.x.as_f32() + size.width.as_f32() - edge),
        bottom: floor(origin.y.as_f32() + size.height.as_f32() - edge),
    };
    Some(covered(&quad.bounds, &quad.content_mask, region).intersect(inside))
}

/// A box with a border.
struct Frame {
    shape: Shape,
    color: Color,
    channels: [Channels; 4],
    dashes: Option<Dashes>,
}

impl Frame {
    fn new(quad: &Quad, shape: Shape) -> Self {
        let color = blend::color(quad.border_color);
        Self {
            shape,
            color,
            channels: [blend::channels(color); 4],
            dashes: match quad.border_style {
                BorderStyle::Solid => None,
                BorderStyle::Dashed => Some(Dashes::new(quad)),
            },
        }
    }

    fn draw(&self, paint: &mut BackgroundPaint<'_>, canvas: &mut Canvas<'_>, area: DamageRegion) {
        let plain = self.shape.plain_rows(&area);
        for y in area.top..plain.start {
            self.draw_row(paint, canvas, &area, y);
        }
        let inside = DamageRegion {
            top: plain.start,
            bottom: plain.end,
            ..area
        };
        for (y, row) in canvas.rows(inside) {
            paint.fill(row, area.left, y);
        }
        for y in plain.end..area.bottom {
            self.draw_row(paint, canvas, &area, y);
        }
    }

    fn draw_row(
        &self,
        paint: &mut BackgroundPaint<'_>,
        canvas: &mut Canvas<'_>,
        area: &DamageRegion,
        y: i32,
    ) {
        let Row { sides, middles } = self.shape.row(y, area);
        for Side { x, whole, border } in sides {
            let covers = whole.iter().zip(border);
            let covers = covers.map(|(&whole, &border)| Cover { whole, border });
            self.blend(paint, canvas, x, y, covers);
        }
        for Middle { columns, cover } in middles {
            if columns.is_empty() {
                continue;
            }
            let x = columns.start;
            if self.dashes.is_some() && cover.border > 0.0 {
                let covers = std::iter::repeat_n(cover, columns.len());
                self.blend(paint, canvas, x, y, covers);
                continue;
            }
            let row = &mut canvas.pixels_from(x, y)[..columns.len()];
            if let Some(wash) = self.wash(cover, paint) {
                wash.blend(row);
            } else if cover.border == 0.0 && cover.whole == 1.0 {
                paint.fill(row, x, y);
            } else {
                let covers = std::iter::repeat_n(cover, columns.len());
                self.blend(paint, canvas, x, y, covers);
            }
        }
    }

    /// The color of pixels that are all covered alike, if the background has only one.
    fn wash(&self, cover: Cover, paint: &BackgroundPaint<'_>) -> Option<Wash> {
        let border = cover.border * self.color[3];
        let background = match paint {
            BackgroundPaint::Solid { color, .. } => *color,
            BackgroundPaint::Varied(_) if border == cover.whole => [0.0; 4],
            BackgroundPaint::Varied(_) => return None,
        };
        let inside = (cover.whole - border) * background[3];
        let alpha = border + inside;
        if alpha <= 0.0 {
            return Some(Wash::Nothing);
        }
        let mut color: Color = std::array::from_fn(|channel| {
            (self.color[channel] * border + background[channel] * inside) / alpha
        });
        color[3] = alpha;
        Some(Wash::new(color))
    }

    /// Draws pixels from column `x` on.
    fn blend(
        &self,
        paint: &mut BackgroundPaint<'_>,
        canvas: &mut Canvas<'_>,
        x: i32,
        y: i32,
        covers: impl ExactSizeIterator<Item = Cover>,
    ) {
        let end = x + covers.len() as i32;
        let mut covers = covers.zip(x..);
        for x in (x..end).step_by(4) {
            let four = paint.four(x, y);
            let mut weights = [[0; 4]; 2];
            for (index, (cover, x)) in covers.by_ref().take(4).enumerate() {
                let mut border = cover.border * self.color[3];
                if let Some(dashes) = &self.dashes
                    && border > 0.0
                {
                    border *= dashes.alpha(x, y);
                }
                weights[0][index] = blend::weight(border);
                weights[1][index] = blend::weight((cover.whole - border) * four.alpha[index]);
            }
            with_four(canvas.pixels_from(x, y), 0, |pixels| {
                blend::blend_neighbors(pixels, [&self.channels, &four.channels], weights);
            });
        }
    }
}

/// A dash is twice as long as the border is wide, and a gap once.
const DASH: f32 = 2.0 / 3.0;

/// Lays out the dashes of a border, along each side of a rectangle or clockwise around a rounded
/// box. Positions are in dash space, where a dash and the gap after it have a length of 1.
struct Dashes {
    center: [f32; 2],
    size: [f32; 2],
    radii: Corners<f32>,
    widths: Edges<f32>,
    is_rounded: bool,
    /// Dash space per pixel along each side.
    sides: Edges<f32>,
    corners: Corners<f32>,
    starts: Starts,
}

/// A side of a box whose border has dashes.
#[derive(Clone, Copy)]
enum BoxSide {
    Top,
    Right,
    Bottom,
    Left,
}

/// Where the corners and the sides after them start, from the top left corner on.
struct Starts {
    right: f32,
    bottom_right: f32,
    bottom_left: f32,
    left: f32,
    top_left: f32,
    end: f32,
}

impl Dashes {
    fn new(quad: &Quad) -> Self {
        let Bounds { origin, size } = quad.bounds;
        let size = [size.width.as_f32(), size.height.as_f32()];
        let center = [
            origin.x.as_f32() + size[0] / 2.0,
            origin.y.as_f32() + size[1] / 2.0,
        ];
        let radii = quad.corner_radii.map(|radius| radius.as_f32());
        let widths = quad.border_widths.map(|width| width.as_f32());
        let sides = widths.map(|&width| if width <= 0.0 { 0.0 } else { 1.0 / 3.0 / width });
        // The slower of the two sides, or the one that has a border.
        let corner = |one: f32, other: f32| {
            if one == 0.0 {
                other
            } else if other == 0.0 {
                one
            } else {
                one.min(other)
            }
        };
        let corners = Corners {
            top_left: corner(sides.top, sides.left),
            top_right: corner(sides.top, sides.right),
            bottom_right: corner(sides.bottom, sides.right),
            bottom_left: corner(sides.bottom, sides.left),
        };
        let arc = |radius: f32, velocity: f32| radius * FRAC_PI_2 * velocity;
        let top = (size[0] - radii.top_left - radii.top_right) * sides.top;
        let right = top + arc(radii.top_right, corners.top_right);
        let bottom_right = right + (size[1] - radii.top_right - radii.bottom_right) * sides.right;
        let bottom = bottom_right + arc(radii.bottom_right, corners.bottom_right);
        let bottom_left =
            bottom + (size[0] - radii.bottom_right - radii.bottom_left) * sides.bottom;
        let left = bottom_left + arc(radii.bottom_left, corners.bottom_left);
        let top_left = left + (size[1] - radii.bottom_left - radii.top_left) * sides.left;
        Self {
            center,
            size,
            is_rounded: radii != Corners::default(),
            starts: Starts {
                right,
                bottom_right,
                bottom_left,
                left,
                top_left,
                end: top_left + arc(radii.top_left, corners.top_left),
            },
            radii,
            widths,
            sides,
            corners,
        }
    }

    /// How much of a pixel on the border a dash covers.
    fn alpha(&self, x: i32, y: i32) -> f32 {
        let from_center = [
            x as f32 + 0.5 - self.center[0],
            y as f32 + 0.5 - self.center[1],
        ];
        let (is_left, is_top) = (from_center[0] < 0.0, from_center[1] < 0.0);
        let (radii, widths) = (&self.radii, &self.widths);
        let radius = match (is_left, is_top) {
            (true, true) => radii.top_left,
            (true, false) => radii.bottom_left,
            (false, true) => radii.top_right,
            (false, false) => radii.bottom_right,
        };
        let from_corner: [f32; 2] =
            std::array::from_fn(|axis| from_center[axis].abs() - self.size[axis] / 2.0);
        let from_middle = from_corner.map(|distance| distance + radius);
        let point: [f32; 2] = std::array::from_fn(|axis| from_center[axis] + self.size[axis] / 2.0);
        // The nearest border to the side and the nearest one above or below, and how deep the pixel
        // is in them.
        let nearest = |axis: usize, is_first: bool, first: f32, last: f32| {
            let to_first = point[axis];
            let to_last = self.size[axis] - point[axis];
            let is_first = if is_first {
                !is_opposite_deeper([to_first, to_last], [first, last])
            } else {
                is_opposite_deeper([to_last, to_first], [last, first])
            };
            if is_first {
                (true, first, inner_edge(first) - to_first)
            } else {
                (false, last, inner_edge(last) - to_last)
            }
        };
        let (is_left, side_width, side_depth) = nearest(0, is_left, widths.left, widths.right);
        let (is_top, flat_width, flat_depth) = nearest(1, is_top, widths.top, widths.bottom);
        // The side whose border the pixel is deeper in.
        let is_horizontal = if cfg!(gpui_overlapping_borders) {
            side_depth < flat_depth
        } else {
            // The original shader chooses by distance to the outer edge.
            from_middle[0] < from_middle[1]
        };
        let side = match (is_horizontal, is_left, is_top) {
            (true, _, true) => BoxSide::Top,
            (true, _, false) => BoxSide::Bottom,
            (false, true, _) => BoxSide::Left,
            (false, false, _) => BoxSide::Right,
        };
        let (position, velocity, length) = if self.is_rounded {
            let (position, velocity) =
                self.position_around(point, from_center, from_middle, radius, side);
            (position, velocity, self.starts.end)
        } else {
            let (axis, width) = if is_horizontal {
                (0, flat_width)
            } else {
                (1, side_width)
            };
            let width = if cfg!(gpui_overlapping_borders) {
                width
            } else if is_horizontal {
                widths.top.max(widths.bottom)
            } else {
                widths.left.max(widths.right)
            };
            if width == 0.0 {
                return 0.0;
            }
            let velocity = 1.0 / 3.0 / width;
            // A side ends with a dash and not with a gap.
            (
                point[axis] * velocity,
                velocity,
                self.size[axis] * velocity - DASH,
            )
        };
        let period = if length >= 1.0 {
            length / length.floor()
        } else if !self.is_rounded && length > DASH {
            // The gap between the dashes at the ends is shorter than usual.
            length
        } else {
            return 1.0;
        };
        let centered = (position + period / 2.0 - DASH / 2.0) % period - period / 2.0;
        let distance = centered.abs() - DASH / 2.0;
        if velocity == 0.0 {
            // There is no border on this side or corner itself. A wide one of the opposite side
            // covers it, or its edge is soft.
            return if distance < 0.0 { 1.0 } else { 0.0 };
        }
        (0.5 - distance / velocity).clamp(0.0, 1.0)
    }

    fn position_around(
        &self,
        point: [f32; 2],
        from_center: [f32; 2],
        from_middle: [f32; 2],
        radius: f32,
        side: BoxSide,
    ) -> (f32, f32) {
        let Self {
            radii,
            sides,
            corners,
            starts,
            ..
        } = self;
        let (is_left, is_top) = (from_center[0] < 0.0, from_center[1] < 0.0);
        if from_middle[0] >= 0.0 && from_middle[1] >= 0.0 {
            // The angle grows clockwise in the bottom right and the top left corner.
            let arc = from_middle[1].atan2(from_middle[0]) * radius;
            return match (is_left, is_top) {
                (false, true) => (starts.right - arc * corners.top_right, corners.top_right),
                (false, false) => (
                    starts.bottom_right + arc * corners.bottom_right,
                    corners.bottom_right,
                ),
                (true, false) => (starts.left - arc * corners.bottom_left, corners.bottom_left),
                (true, true) => (starts.top_left + arc * corners.top_left, corners.top_left),
            };
        }
        match side {
            BoxSide::Top => ((point[0] - radii.top_left) * sides.top, sides.top),
            BoxSide::Bottom => (
                starts.bottom_left - (point[0] - radii.bottom_left) * sides.bottom,
                sides.bottom,
            ),
            BoxSide::Left => (
                starts.top_left - (point[1] - radii.top_left) * sides.left,
                sides.left,
            ),
            BoxSide::Right => (
                starts.right + (point[1] - radii.top_right) * sides.right,
                sides.right,
            ),
        }
    }
}
