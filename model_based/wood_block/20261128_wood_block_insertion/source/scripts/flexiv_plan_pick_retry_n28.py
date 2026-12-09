import json
import sys
from pathlib import Path
import cv2
import numpy as np
from checker_camera_n27 import CheckerDetector
from flexiv_wood_slot_multiview_n28 import calculate
from slot_multiview_align_n28 import View, dimensions_for, draw_polygon, fit_rectangle, polygon

image_path, previous, directory = map(Path,sys.argv[1:])
photo=json.loads(image_path.with_suffix('.json').read_text())
image=cv2.imread(str(image_path))
geometry=json.loads((previous/'plan_geometry.json').read_text())
geometry['start_tcp_pose']=photo['tcp']
view=View(geometry,photo['tcp'],photo['intrinsics'])
board=CheckerDetector(view.K,view.D).detect(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY))
if board is None or board[-1]>.5:
    raise ValueError('The board is not clear enough.')
rvec,tvec=board[:2]
normal=view.world_camera[:3,:3]@(-cv2.Rodrigues(rvec)[0][:,2])
if normal@view.normal<np.cos(np.deg2rad(.9)):
    raise ValueError('Unexpected reference board orientation.')
geometry['table_normal_world']=normal.tolist()
geometry['board_origin_world']=(view.world_camera@np.r_[tvec.ravel(),1.])[:3].tolist()
view=View(geometry,photo['tcp'],photo['intrinsics'])
marked=image.copy()
for name in ('block','opening'):
    part=geometry[name]
    center=np.asarray(part['top_center_world_m'])
    axis=np.asarray(part['edge_direction_world'])
    axis-=normal*(axis@normal)
    axis/=np.linalg.norm(axis)
    dims=dimensions_for(part)
    fitted, _, edges, contrast=fit_rectangle(view,image,center,axis,dims,opening=name=='opening',refine_angle=False)
    if min(contrast)<5 or np.linalg.norm(fitted-center)>.003:
        raise ValueError(f'{name} did not match the scene.')
    if name=='block':
        related=[json.loads(file.read_text())['measurement']['block_center_world_m']
                 for file in sorted(previous.glob('closed-at-pickup-contour-*.json'))]
        actual=np.median(related,axis=0)
        actual+=normal*((fitted-actual)@normal)
        if np.linalg.norm(fitted-actual)>.002:
            raise ValueError('The block moved beyond the measured closure shift.')
        print('BLOCK LOW/HIGH CENTERS MM',np.round(actual*1000,2),np.round(fitted*1000,2))
        fitted=actual
    pixels=view.project(polygon(fitted,axis,np.cross(axis,normal),*dims))
    draw_polygon(marked,pixels,(0,220,0))
    part.update(top_center_world_m=fitted.tolist(),floor_at_center_world_m=(fitted-part['height_m']*normal).tolist(),
                edge_direction_world=axis.tolist(),pixel_corners=pixels.tolist())
    print(name,np.round(fitted*1000,2),'contrast',contrast)
_,plan=calculate(geometry)
print('HOVER ERROR MM',1000*np.linalg.norm(np.asarray(photo['tcp'][:3])-plan['cube hover'][:3]))
directory.mkdir(exist_ok=False)
(directory/'plan_geometry.json').write_text(json.dumps(geometry,indent=2))
(directory/'hd_intrinsics.json').write_text(json.dumps(photo['intrinsics'],indent=2))
cv2.imwrite(str(directory/'hd.png'),image)
cv2.imwrite(str(directory/'plan_geometry.png'),marked)
part=geometry['block']
(directory/'pickup-texture-reference.json').write_text(json.dumps({
    'path':str(directory/'hd.png'),'tcp':photo['tcp'],'intrinsics':photo['intrinsics'],
    'center_m':part['top_center_world_m'],'axis':part['edge_direction_world'],
    'dims_m':dimensions_for(part).tolist(),
},indent=2))
