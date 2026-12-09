import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from measure_yellow_pick_n27 import matrix, homogeneous
from teaching.wood_slot_geometry import aperture_clearance, fit_rectangle, measure_closure_shift


EXTRINSIC = Path("../drone-battery-placement/hand-eye-calibration/captures/flexiv-checker-grid-20261127T082744Z/hand-eye-candidate.json")
JAW_CENTER_TCP = np.array([-.0007, .003, 0.])


def unit(vector):
    return vector / np.linalg.norm(vector)


def polygon(center, across, down, width, height):
    return np.asarray(center) + np.array([
        -.5*width*across-.5*height*down, .5*width*across-.5*height*down,
        .5*width*across+.5*height*down, -.5*width*across+.5*height*down,
    ])


def verify_scene(directory, newest):
    expected=cv2.imread(str(directory/"hd.png"),cv2.IMREAD_GRAYSCALE)
    current=cv2.cvtColor(newest,cv2.COLOR_BGR2GRAY)
    if expected is None or expected.shape != current.shape:
        raise RuntimeError("The view no longer matches the camera profile used for planning.")
    geo=json.loads((directory/"plan_geometry.json").read_text())
    for part in ("opening", "block"):
        pixels=np.asarray(geo[part]["pixel_corners"])
        x0,y0=(np.floor(pixels.min(axis=0))-9).astype(int)
        x1,y1=(np.ceil(pixels.max(axis=0))+9).astype(int)
        radius=11
        if min(x0,y0)<radius or x1+radius>current.shape[1] or y1+radius>current.shape[0]:
            raise ValueError("An object is too close to an image boundary.")
        region=current[y0-radius:y1+radius,x0-radius:x1+radius]
        similarity=cv2.matchTemplate(region,expected[y0:y1,x0:x1],cv2.TM_CCOEFF_NORMED)
        _,score,_,location=cv2.minMaxLoc(similarity)
        if score < .91 or np.linalg.norm(np.asarray(location)-radius)>5:
            raise RuntimeError("The wood block or slot moved after the approach points were measured.")


class View:
    def __init__(self, geometry, tcp, intrinsics):
        self.normal=unit(np.asarray(geometry["table_normal_world"]))
        self.K=np.array([[intrinsics["fx"],0,intrinsics["cx"]],
                         [0,intrinsics["fy"],intrinsics["cy"]],[0,0,1.]])
        self.D=np.asarray(intrinsics["coeffs"])
        hand_eye=np.asarray(json.loads(EXTRINSIC.read_text())["T_camera_to_gripper"])
        self.world_tcp=matrix(tcp)
        self.world_camera=self.world_tcp@hand_eye
        self.camera_world=np.linalg.inv(self.world_camera)

    def project(self, points):
        camera=np.ascontiguousarray((homogeneous(points)@self.camera_world.T)[:,:3])
        if np.any(camera[:,2]<=0):
            raise ValueError("The object is behind the camera.")
        return cv2.projectPoints(camera,np.zeros(3),np.zeros(3),self.K,self.D)[0].reshape(-1,2)

    def intersect(self, pixels, height):
        rays=homogeneous(cv2.undistortPoints(pixels.astype(float).reshape(-1,1,2),self.K,self.D).reshape(-1,2))
        xyz=self.world_camera[:3,3]
        selectors=rays@self.world_camera[:3,:3].T
        return xyz+selectors*((height-xyz@self.normal)/(selectors@self.normal))[:,None]


def lengths(points):
    return np.linalg.norm(np.roll(points,-1,axis=0)-points,axis=1)


def first_edge(points):
    return unit(unit(points[1]-points[0])+unit(points[2]-points[3]))


def angle(initial, target, normal):
    return math.degrees(math.atan2(normal@np.cross(initial,target),initial@target))


def draw_polygon(image, pixels, color):
    cv2.polylines(image,[pixels.round().astype(np.int32)],True,color,2)


def dimensions_for(part):
    pairs=np.asarray(part["side_lengths_m"]).reshape(2,2)
    return pairs.mean(axis=0)


def locate_pick(geo, view, image):
    n=view.normal
    block=geo["block"]
    top=np.asarray(block["top_center_world_m"])
    across=np.asarray(block["edge_direction_world"])
    dimensions=dimensions_for(block)
    center,axis,sides,_=fit_rectangle(view,image,top,across,dimensions,refine_angle=False)
    correction=center-top
    yaw=angle(across,axis,n)
    if np.linalg.norm(correction)>.004 or abs(yaw)>4.:
        raise ValueError("The block center or angle differs too much from the plan.")
    overlay=image.copy()
    draw_polygon(overlay,view.project(polygon(top,across,np.cross(across,n),*dimensions)),(0,200,255))
    draw_polygon(overlay,view.project(polygon(center,axis,np.cross(axis,n),*sides)),(0,220,0))
    return correction,yaw,overlay


def assess_open_grasp(geo, view, image):
    translation,yaw,overlay=locate_pick(geo,view,image)
    block=geo["block"]
    n=view.normal
    top=np.asarray(block["top_center_world_m"])
    center=top+translation
    tool=view.world_tcp
    jaw_center=tool[:3,:3]@JAW_CENTER_TCP+tool[:3,3]
    jaw_at_top=jaw_center+n*((center-jaw_center)@n)
    error=center-jaw_at_top

    block_edge=Rotation.from_rotvec(n*math.radians(yaw)).apply(block["edge_direction_world"])
    jaw_edge=unit(tool[:3,0]-n*(tool[:3,0]@n))
    if jaw_edge@block_edge<0:
        jaw_edge=-jaw_edge
    residual_yaw=angle(jaw_edge,block_edge,n)

    center_pixel,jaw_pixel=view.project([center,jaw_at_top]).round().astype(int)
    cv2.drawMarker(overlay,tuple(center_pixel),(0,220,0),cv2.MARKER_CROSS,18,1)
    cv2.drawMarker(overlay,tuple(jaw_pixel),(255,0,255),cv2.MARKER_TILTED_CROSS,18,1)
    return {"correction_world_m":error.tolist(),"yaw_deg":residual_yaw,
            "block_center_world_m":center.tolist()},overlay


def pickup_texture(path, geometry):
    reference = json.loads(path.read_text())
    base_image = cv2.imread(reference["path"])
    if base_image is None:
        raise ValueError("The pre-close texture reference is unavailable.")
    base = View(geometry,reference["tcp"],reference["intrinsics"])
    center = np.asarray(reference["center_m"])
    axis = np.asarray(reference["axis"])
    dims = np.asarray(reference["dims_m"])

    def verify_target(geometry,view,image):
        n = view.normal
        shift,score = measure_closure_shift(base_image,base,image,view,center,axis,dims)
        block = center+shift
        tool = view.world_tcp
        jaws = tool[:3,:3]@JAW_CENTER_TCP+tool[:3,3]
        jaws += n*((block-jaws)@n)
        jaw_axis = unit(tool[:3,0]-n*(n@tool[:3,0]))
        if jaw_axis@axis<0:
            jaw_axis = -jaw_axis
        a,b = view.project([jaws,block]).round().astype(int)
        overlay = image.copy()
        cv2.drawMarker(overlay,tuple(a),(255,0,255),cv2.MARKER_TILTED_CROSS,18,1)
        cv2.drawMarker(overlay,tuple(b),(0,220,0),cv2.MARKER_CROSS,18,1)
        return {
            "correction_world_m":(block-jaws).tolist(),"yaw_deg":angle(jaw_axis,axis,n),
            "block_center_world_m":block.tolist(),"match_score":score,
        },overlay

    return verify_target


def held_outline(geo, view, image):
    n=view.normal
    tool=view.world_tcp
    block=geo["block"]
    center=(tool@np.r_[JAW_CENTER_TCP[:2],.046-block["height_m"],1.])[:3]
    top_before_close=np.asarray(block["top_center_world_m"])
    motion_since_close=tool[:3,3]-np.asarray(geo["grasp_tcp_m"])
    height=(top_before_close+motion_since_close)@n
    center+=n*(height-center@n)
    dimensions=dimensions_for(block)
    fit_center,axis,dims,quality=fit_rectangle(view,image,center,-tool[:3,0],dimensions)
    if np.min(quality)<4.5 or np.max(abs(dims-dimensions))>.0022:
        raise ValueError("The held outline does not match the block from pickup.")
    corners=polygon(fit_center,axis,np.cross(axis,n),*dims)
    return view.project(corners),corners


def assess_grasp(geo, view, image):
    pixels,corners=held_outline(geo,view,image)
    tool=view.world_tcp
    center_tcp=(corners.mean(axis=0)-tool[:3,3])@tool[:3,:2]
    yaw=angle(first_edge(corners),-tool[:3,0],view.normal)
    overlay=image.copy()
    draw_polygon(overlay,pixels,(0,220,0))
    return {"center_error_tcp_xy_m":(center_tcp-JAW_CENTER_TCP[:2]).tolist(),
            "yaw_deg":yaw,"dimensions_m":(lengths(corners)[:2]).tolist()},overlay


def measure_aperture(geo, view, image):
    opening=geo["opening"]
    n=view.normal
    center=np.asarray(opening["top_center_world_m"])
    across=np.asarray(opening["edge_direction_world"])
    center,axis,dims,quality=fit_rectangle(
        view,image,center,across,dimensions_for(opening),opening=True,refine_angle=False)
    corners=view.project(polygon(center,axis,np.cross(axis,n),*dims))
    if (np.any(corners<20) or np.any(corners>[image.shape[1]-20,image.shape[0]-20])
            or min(quality)<5.):
        raise ValueError("The reference view does not show four unobstructed opening edges.")
    overlay=image.copy()
    draw_polygon(overlay,corners,(0,220,255))
    return {"center_m":center.tolist(),"axis":axis.tolist(),"dimensions_m":dims.tolist()},overlay


def assess(geo, view, img, *, rim_registration=None):
    n=view.normal
    world_tcp=view.world_tcp
    reference=geo["aperture_reference"]
    reference_dims=np.asarray(reference["dimensions_m"])
    registration={}
    if rim_registration is None:
        target,side,measured_dims,quality=fit_rectangle(
            view,img,np.asarray(reference["center_m"]),np.asarray(reference["axis"]),
            reference_dims,opening=True,full_rim=False)
        if min(quality)<5.:
            raise ValueError("The rim in the final view could not be matched to the reference.")
    else:
        target,side,registration=rim_registration.locate(view,img)
        measured_dims=reference_dims
    along=np.cross(side,n)
    slot_pixels=view.project(polygon(target,side,along,*measured_dims))
    cube_pixels,corners=held_outline(geo,view,img)
    held_center=corners.mean(axis=0)
    held_axis=first_edge(corners)
    yaw=angle(held_axis,side,n)
    pivot=world_tcp[:3,3]
    aperture=np.minimum(measured_dims,reference_dims)
    axes=np.column_stack((side,along))
    margins,footprint_center=aperture_clearance(corners,target,axes,aperture)
    rotated=Rotation.from_rotvec(n*math.radians(yaw)).apply(corners-pivot)+pivot
    _,rotated_center=aperture_clearance(rotated,target,axes,aperture)
    delta=-(axes@rotated_center)
    center_error=target-held_center
    center_error-=n*(center_error@n)
    grip_offset=(held_center-pivot)@world_tcp[:3,:2]
    overlay=img.copy()
    draw_polygon(overlay,cube_pixels,(0,220,0))
    cv2.polylines(overlay,[slot_pixels[:2].round().astype(np.int32)],False,(0,220,255),2)
    for top,bottom in ((0,3),(1,2)):
        edge=slot_pixels[top]
        visible_end=edge+.60*(slot_pixels[bottom]-edge)
        cv2.line(overlay,tuple(edge.round().astype(int)),tuple(visible_end.round().astype(int)),
                 (0,220,255),2)
    return {
        "correction_world_m":delta.tolist(), "center_error_world_m":center_error.tolist(),
        "yaw_deg":yaw, "minimum_margin_m":float(margins.min()),
        "left_right_clearance_m":margins[0].tolist(),
        "fore_aft_clearance_m":margins[1].tolist(),
        "lateral_center_error_m":float(footprint_center[0]),
        "slot_lateral_axis_world":side.tolist(),
        "gripped_center_tcp_xy_m":grip_offset.tolist(),
        **registration,
    }, overlay
