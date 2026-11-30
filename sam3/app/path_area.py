"""SVG path 面积，逐行对齐 cvat/apps/engine/utils.py 的 get_path_info（area 字段）。

cvat 用它算 detect_smaller_regions 的 contour_size，这边必须同口径，小区块判断才对得上；
修改时两边一起改。
"""
import re

from shapely.geometry import MultiPolygon, Polygon

# 面积小于该阈值的图形视为噪声，直接判为无效路径
MIN_VALID_AREA = 0.1


def _bezier_sample(p0, p1, p2, p3, samples=40):
    """三次贝塞尔曲线采样"""
    points = []
    for i in range(1, samples + 1):
        t = i / samples
        x = (1-t)**3*p0[0] + 3*(1-t)**2*t*p1[0] + 3*(1-t)*t**2*p2[0] + t**3*p3[0]
        y = (1-t)**3*p0[1] + 3*(1-t)**2*t*p1[1] + 3*(1-t)*t**2*p2[1] + t**3*p3[1]
        points.append((x, y))
    return points


def parse_svg_path_to_rings(d: str) -> list[list[tuple[float, float]]]:
    """解析 SVG path 为多个环，每个 M...Z 子路径一个环；只认 M/L/H/V/C/Z（与 cvat 一致）。"""
    if not d or not isinstance(d, str):
        return []

    rings = []
    current_ring = []
    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0

    for cmd, params in re.findall(r'([MLHVCSQTAZmlhvcsqtaz])([^MLHVCSQTAZmlhvcsqtaz]*)', d):
        nums = [float(n) for n in re.findall(r'-?[\d.]+(?:e[+-]?\d+)?', params)]
        is_rel = cmd.islower()
        cmd = cmd.upper()

        if cmd == 'M':
            if len(current_ring) >= 3:
                rings.append(current_ring)
            current_ring = []
            for i in range(0, len(nums) - 1, 2):
                if is_rel:
                    cx, cy = cx + nums[i], cy + nums[i+1]
                else:
                    cx, cy = nums[i], nums[i+1]
                if i == 0:
                    sx, sy = cx, cy
                current_ring.append((cx, cy))
        elif cmd == 'L':
            for i in range(0, len(nums) - 1, 2):
                cx, cy = (cx + nums[i], cy + nums[i+1]) if is_rel else (nums[i], nums[i+1])
                current_ring.append((cx, cy))
        elif cmd == 'H':
            for n in nums:
                cx = cx + n if is_rel else n
                current_ring.append((cx, cy))
        elif cmd == 'V':
            for n in nums:
                cy = cy + n if is_rel else n
                current_ring.append((cx, cy))
        elif cmd == 'C':
            for i in range(0, len(nums), 6):
                if i + 5 >= len(nums):
                    break
                if is_rel:
                    p1, p2, p3 = (cx + nums[i], cy + nums[i+1]), (cx + nums[i+2], cy + nums[i+3]), (cx + nums[i+4], cy + nums[i+5])
                else:
                    p1, p2, p3 = (nums[i], nums[i+1]), (nums[i+2], nums[i+3]), (nums[i+4], nums[i+5])
                current_ring.extend(_bezier_sample((cx, cy), p1, p2, p3))
                cx, cy = p3
        elif cmd == 'Z':
            if current_ring and (cx != sx or cy != sy):
                current_ring.append((sx, sy))
            cx, cy = sx, sy

    if len(current_ring) >= 3:
        rings.append(current_ring)

    return rings


def _build_polygon_from_rings(rings: list[list[tuple[float, float]]]):
    """被偶数个环包住的是实心轮廓，奇数个是镂空，镂空挂到包住它的最小实心轮廓上；多块时返回面积最大的那块。"""
    items = []
    for ring in rings:
        ring_poly = Polygon(ring)
        if not ring_poly.is_valid:
            ring_poly = ring_poly.buffer(0)
        if ring_poly.is_empty or ring_poly.area <= 0:
            continue
        items.append({
            'ring': ring,
            'poly': ring_poly,
            'area': ring_poly.area,
            'point': ring_poly.representative_point(),
        })

    if not items:
        return None

    for item in items:
        item['containers'] = [
            j for j, other in enumerate(items)
            if other is not item and other['area'] > item['area'] and other['poly'].contains(item['point'])
        ]

    holes_by_shell = {i: [] for i, item in enumerate(items) if len(item['containers']) % 2 == 0}
    for item in items:
        if len(item['containers']) % 2 == 1:
            parent = min(item['containers'], key=lambda j: items[j]['area'])
            if parent in holes_by_shell:
                holes_by_shell[parent].append(item['ring'])

    pieces = []
    for shell_idx, holes in holes_by_shell.items():
        piece = Polygon(items[shell_idx]['ring'], holes)
        if not piece.is_valid:
            piece = piece.buffer(0)
        if isinstance(piece, MultiPolygon):
            pieces.extend(piece.geoms)
        elif not piece.is_empty:
            pieces.append(piece)

    if not pieces:
        return None
    return max(pieces, key=lambda p: p.area)


def path_area(path_d: str) -> int:
    """cvat get_path_info 的 area：几何面积取整且至少为 1；解析失败或面积过小返回 0。"""
    try:
        rings = parse_svg_path_to_rings(path_d)
        if not rings:
            return 0

        if len(rings) == 1:
            polygon = Polygon(rings[0])
        else:
            polygon = _build_polygon_from_rings(rings)
            if polygon is None:
                return 0

        if not polygon.is_valid:
            polygon = polygon.buffer(0)

        if isinstance(polygon, MultiPolygon):
            polygon = max(polygon.geoms, key=lambda p: p.area)

        if polygon.is_empty or polygon.area < MIN_VALID_AREA:
            return 0

        return max(1, int(abs(polygon.area)))
    except Exception:
        return 0
