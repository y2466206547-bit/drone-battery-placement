"""Fit the edges of a wood block or opening in a rectified metric image."""

import cv2
import numpy as np


def fit_rectangle(view, image, center, across, dimensions, *, opening=False, full_rim=True,
                  refine_angle=True):
    """Return the center, edge direction, dimensions, and edge contrast in order.

    For an opening partly hidden by the gripped block, use the measured depth
    from a view of the full rim and fit the other three edges.
    """
    normal = view.normal
    across = np.asarray(across) - normal * np.dot(across, normal)
    across /= np.linalg.norm(across)
    down = np.cross(across, normal)
    width, height = np.asarray(dimensions) * 1000
    pitch_mm = .2
    coordinates = np.arange(-27., 27.01, pitch_mm)
    grid_x, grid_y = np.meshgrid(coordinates, coordinates)
    plane = center + (grid_x[..., None] * across + grid_y[..., None] * down) * .001
    remap = view.project(plane.reshape(-1, 3)).reshape(*grid_x.shape, 2).astype(np.float32)
    patch = cv2.remap(image, remap, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
    channel = lab[:, :, 2] + (.10 if opening else .15) * lab[:, :, 0]

    def read(points):
        pixels = points / pitch_mm + (len(coordinates) - 1) / 2
        return cv2.remap(channel, pixels[:, :, 0].astype(np.float32),
                         pixels[:, :, 1].astype(np.float32), cv2.INTER_LINEAR)

    offsets = np.arange(-4., 4.01, pitch_mm)
    nominal = .5 * np.array([[-width, -height], [width, -height],
                              [width, height], [-width, height]])
    inward = np.array([[0., 1.], [-1., 0.], [0., -1.], [1., 0.]])
    scan_direction = -inward if opening else inward
    edges = (0, 1, 2, 3) if full_rim else (0, 1, 3)
    fractions = np.linspace(.18, .75, 41)[:, None]
    best = None
    # The angle of an occluded rim comes from the previous full-rim survey.
    yaw_candidates = np.arange(-5., 5.01, .25) if full_rim and refine_angle else (0.,)
    for yaw in yaw_candidates:
        theta = np.deg2rad(yaw)
        cosine, sine = np.cos(theta), np.sin(theta)
        rotation = np.array([[cosine, -sine], [sine, cosine]])
        corners = nominal @ rotation.T
        support_by_edge = {}
        positions = np.zeros(4)
        for edge in edges:
            direction = scan_direction[edge] @ rotation.T
            start, end = corners[edge], corners[(edge + 1) % 4]
            if not full_rim and edge == 3:
                start, end = end, start
            midline = start + fractions * (end - start)
            strip = midline[None, :, :] + offsets[:, None, None] * direction
            contrast = read(strip + .75 * direction) - read(strip - .75 * direction)
            # A single high-contrast checker cell should not dominate an edge.
            support = np.median(contrast, axis=1) + .12 * np.percentile(contrast, 70, axis=1)
            support_by_edge[edge] = support
            best_offset = np.argmax(support - .15 * offsets**2)
            positions[edge] = offsets[best_offset]

        sign = 1 if opening else -1
        if not full_rim:
            # Match both side edges at once to avoid choosing a shadow that
            # is inconsistent with the width measured in the unobstructed view.
            right = support_by_edge[1]
            left = support_by_edge[3]
            width_delta = offsets[:, None] + offsets[None, :]
            pair_score = (right[:, None] + left[None, :] - .15 * (
                offsets[:, None]**2 + offsets[None, :]**2) - .8 * width_delta**2)
            valid = (abs(width_delta) <= .8) & (right[:, None] >= 3.) & (left[None, :] >= 3.)
            if not np.any(valid):
                continue
            right_index, left_index = np.unravel_index(
                np.argmax(np.where(valid, pair_score, -np.inf)), pair_score.shape)
            positions[1], positions[3] = offsets[right_index], offsets[left_index]
            positions[2] = -positions[0]
        qualities = [support_by_edge[edge][np.argmin(abs(offsets - positions[edge]))]
                     for edge in edges]
        dimensions_mm = np.array([width, height]) + sign * np.array([
            positions[1] + positions[3], positions[0] + positions[2],
        ])
        if (np.any(abs(dimensions_mm - [width, height]) > 2.8)
                or min(qualities) < 3.0 or max(abs(positions)) >= 3.9):
            continue
        score = np.log(qualities).sum() - .020 * np.sum(positions**2) - .12 * yaw**2
        if best is None or score > best[0]:
            shift = .5 * sign * np.array([positions[1] - positions[3], positions[2] - positions[0]])
            best = (score, (shift @ rotation.T) * .001, cosine, sine, dimensions_mm, qualities)

    if best is None:
        raise ValueError("The visible wooden edges did not fit the expected rectangle.")
    _, shift, cosine, sine, fitted_mm, qualities = best
    fitted_center = center + shift[0] * across + shift[1] * down
    fitted_axis = cosine * across + sine * down
    return fitted_center, fitted_axis, fitted_mm * .001, np.asarray(qualities)


def aperture_clearance(corners, center, axes, dimensions):
    """Return the gaps at the opposing walls and the midpoint of the footprint."""
    projected = (np.asarray(corners) - center) @ axes
    near = projected.min(axis=0)
    far = projected.max(axis=0)
    half = .5 * np.asarray(dimensions)
    return np.stack((near + half, half - far), axis=1), .5 * (near + far)


def measure_closure_shift(before, before_view, after, after_view, center, across, dimensions,
                          *, expected_motion=None):
    """Measure top-surface motion after accounting for an expected rigid transform."""
    normal = before_view.normal
    across = np.asarray(across) - normal * np.dot(across, normal)
    across /= np.linalg.norm(across)
    down = np.cross(across, normal)
    width_mm, height_mm = np.asarray(dimensions) * 1000
    pitch_mm = .2
    search = 15
    inner_x = int(.24 * width_mm / pitch_mm)
    inner_y = int(.24 * height_mm / pitch_mm)
    if min(inner_x, inner_y) < 8:
        raise ValueError("The top surface is too small for a reliable closure measurement.")
    x = np.arange(-inner_x - search, inner_x + search + 1) * pitch_mm
    y = np.arange(-inner_y - search, inner_y + search + 1) * pitch_mm
    u, v = np.meshgrid(x, y)
    points = center + .001 * (u[..., None] * across + v[..., None] * down)

    def texture(image, view, world_points):
        pixels = view.project(world_points.reshape(-1, 3)).reshape(*u.shape, 2).astype(np.float32)
        if np.any(pixels < 2) or np.any(pixels > [image.shape[1] - 3, image.shape[0] - 3]):
            raise ValueError("The full object texture search window is outside the image.")
        patch = cv2.remap(image, pixels, None, cv2.INTER_LINEAR)
        return cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)

    expected_points = points
    if expected_motion is not None:
        expected_points = points @ expected_motion[:3, :3].T + expected_motion[:3, 3]
    initial = texture(before, before_view, points)
    current = texture(after, after_view, expected_points)

    def subpixel(left, middle, right):
        curvature = left - 2 * middle + right
        return .5 * (left - right) / curvature if curvature < -1.e-6 else 0.

    def match(fine_sigma, broad_sigma, *, horizontal=False, rows=(0.,1.), minimum_texture=1.1):
        def band(gray):
            fine = cv2.GaussianBlur(gray, (0, 0), fine_sigma)
            if horizontal:
                return fine - cv2.GaussianBlur(fine, (0, 0), broad_sigma, sigmaY=.8)
            return fine - cv2.GaussianBlur(gray, (0, 0), broad_sigma)

        template_height=initial.shape[0]-2*search
        top,bottom=(search+round(fraction*template_height) for fraction in rows)
        template = band(initial)[top:bottom, search:-search]
        if np.std(template) < minimum_texture:
            raise ValueError("The top surface has too little texture to measure closure shift.")
        scores = cv2.matchTemplate(band(current)[top-search:bottom+search],
                                   template, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (px, py) = cv2.minMaxLoc(scores)
        if not (0 < px < scores.shape[1] - 1 and 0 < py < scores.shape[0] - 1):
            raise ValueError("The peak falls outside the verified object motion range.")
        dx = px - search + subpixel(scores[py, px - 1], peak, scores[py, px + 1])
        dy = py - search + subpixel(scores[py - 1, px], peak, scores[py + 1, px])
        scores[max(py - 4, 0):py + 5, max(px - 4, 0):px + 5] = -1
        return np.array([dx, dy]), peak, peak - float(scores.max())

    def full_patch_match():
        shift,peak,uniqueness=match(1.2,18.)
        if peak>=.85 and uniqueness>=.045:
            return shift,peak
        fine_shift,fine_peak,gap=match(1.,4.)
        fine_clear=fine_peak>=.55 and gap>=.12
        if (fine_clear and peak>=.70 and uniqueness>=.035
                and np.linalg.norm(fine_shift-shift)<=1.5):
            return fine_shift,fine_peak
        row_shift,row_peak,row_gap=match(1.,12.,horizontal=True)
        if not fine_clear or np.linalg.norm(row_shift-fine_shift)>1.25:
            fine_shift,fine_peak,gap=match(1.,4.,rows=(.5,1.))
            fine_clear=fine_peak>=.65 and gap>=.14
        if (fine_clear and row_peak>=.42 and row_gap>=.18
                and np.linalg.norm(row_shift-fine_shift)<=1.25):
            return fine_shift,fine_peak
        raise ValueError("The wood grain does not confirm the motion through the shadow.")

    try:
        shift,peak=full_patch_match()
    except ValueError:
        # A sharp shadow across the center can dominate the wider filters.
        # Require consistent motion from two nonoverlapping texture strips.
        first,p1,g1=match(1.,3.,rows=(.49,.75),minimum_texture=.55)
        second,p2,g2=match(1.,3.,rows=(.75,1.),minimum_texture=.55)
        if min(p1,p2)<.60 or min(g1,g2)<.12 or np.linalg.norm(first-second)>1.25:
            raise ValueError("The two wood texture strips do not confirm the same motion.")
        shift,peak=.5*(first+second),min(p1,p2)
    dx, dy = shift
    return .001 * pitch_mm * (dx * across + dy * down), peak
