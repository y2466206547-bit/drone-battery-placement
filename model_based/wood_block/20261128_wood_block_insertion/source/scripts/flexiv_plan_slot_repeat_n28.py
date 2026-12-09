import json
import sys
from pathlib import Path

import cv2
import numpy as np

from checker_camera_n27 import CheckerDetector
from slot_multiview_align_n28 import View, dimensions_for, draw_polygon, first_edge, fit_rectangle, polygon

image_path, previous, directory = map(Path,sys.argv[1:])
photo = json.loads(image_path.with_suffix('.json').read_text())
image = cv2.imread(str(image_path))
geometry = json.loads((previous/'plan_geometry.json').read_text())
geometry['start_tcp_pose'] = photo['tcp']
view = View(geometry, photo['tcp'], photo['intrinsics'])
checker = CheckerDetector(view.K,view.D).detect(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY))
if checker is None or checker[-1] > .5:
    raise ValueError('The table fiducials are not clear.')
rvec,tvec=checker[:2]
normal=view.world_camera[:3,:3]@(-cv2.Rodrigues(rvec)[0][:,2])
if normal@view.normal < np.cos(np.deg2rad(.9)):
    raise ValueError('The board angle changed beyond the previous calibration.')
geometry['table_normal_world']=normal.tolist()
geometry['board_origin_world']=(view.world_camera@np.r_[tvec.ravel(),1.])[:3].tolist()
view=View(geometry,photo['tcp'],photo['intrinsics'])
marked=image.copy()
for name, corners in {
    'block': [[876,533],[952,538],[948,612],[873,608]],
    'opening': [[622,530],[696,531],[694,607],[621,606]],
}.items():
    part=geometry[name]
    height=part['height_m']
    top_height=np.asarray(part['floor_at_center_world_m'])@normal+height
    points=view.intersect(np.array(corners,dtype=float),top_height)
    center=points.mean(axis=0)
    axis=first_edge(points)
    if axis@np.asarray(part['edge_direction_world']) < 0:
        axis=-axis
    dims=dimensions_for(part)
    center,axis,fitted,contrast=fit_rectangle(view,image,center,axis,dims,opening=name=='opening')
    if min(contrast)<5 or max(abs(fitted-dims))>.002:
        raise ValueError(f'The {name} edges are ambiguous: {fitted}, {contrast}.')
    pixels=view.project(polygon(center,axis,np.cross(axis,normal),*dims))
    part.update(top_center_world_m=center.tolist(),floor_at_center_world_m=(center-height*normal).tolist(),
                edge_direction_world=axis.tolist(),pixel_corners=pixels.tolist())
    draw_polygon(marked,pixels,(0,220,0))
    print(name,'center mm',np.round(center*1000,2),'axis',axis,'dimensions mm',np.round(fitted*1000,2),'contrast',contrast)
directory.mkdir(exist_ok=False)
(directory/'plan_geometry.json').write_text(json.dumps(geometry,indent=2))
(directory/'hd_intrinsics.json').write_text(json.dumps(photo['intrinsics'],indent=2))
cv2.imwrite(str(directory/'hd.png'),image)
cv2.imwrite(str(directory/'plan_geometry.png'),marked)
