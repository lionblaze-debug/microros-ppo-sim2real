"""Existing visual-box ranging and a separate synthetic passive tag bench."""
from collections import defaultdict
import sys

import mujoco
import numpy as np

from algorithm_v12.diagnose import freeze,save
from algorithm_v15.env import DiagnosticEnv,OUT
from hardware_v11.model import PACKAGE
from hardware_v11.verify import place


def percentiles(values):
    return dict(n=len(values),median=float(np.median(values)) if values else None,
                p90=float(np.quantile(values,.9)) if values else None)


def main():
    sys.path.insert(0,str(PACKAGE/"vendor"))
    import cv2 as cv
    tag_side=.060
    tag_family=cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
    detector=cv.aruco.ArucoDetector(tag_family)
    stamp=cv.aruco.generateImageMarker(tag_family,13,120)
    src=np.array([[0,0],[119,0],[119,119],[0,119]],np.float32)
    half=tag_side/2
    points=np.array([[-half,half,0],[half,half,0],[half,-half,0],[-half,-half,0]],dtype=float)
    env=DiagnosticEnv("static_empty",gimbal="fixed")
    rows=[]
    try:
        for distance in (.35,.55,.75,1.,1.4,1.8,2.4,3.0):
            for yaw in (0,30,60,75):
                for pan,tilt in ((0.,0.),(.10,.09)):
                    place(env,red=(-1.0,0.,0.),blue=(-1.+distance,.04*distance,np.deg2rad(yaw)))
                    env.data.qpos[env.servo_joint]=[pan,tilt]
                    mujoco.mj_forward(env.model,env.data)
                    m=env.model
                    d=env.data
                    vision=env.vision
                    origin=d.site_xpos[env.optics]
                    axes=d.site_xmat[env.optics].reshape(3,3)
                    marker=d.geom_xpos[env.marker]
                    blue_axes=d.geom_xmat[env.marker].reshape(3,3)
                    face=marker-(m.geom_size[env.marker,0]+.001)*blue_axes[:,0]
                    red_optical=(face-origin)@axes
                    world=face - points[:,0,None]*blue_axes[:,1]+points[:,1,None]*blue_axes[:,2]
                    optics=(world-origin)@axes
                    center=np.array([vision.width/2,vision.height/2])
                    uv=center-vision.f*optics[:,1:]/optics[:,0,None]
                    camera=np.array([[vision.f,0,center[0]],[0,vision.f,center[1]],[0,0,1]],float)
                    image=cv.warpPerspective(stamp,cv.getPerspectiveTransform(src,uv.astype(np.float32)),
                        (vision.width,vision.height),borderValue=236)
                    detection=vision.capture(m,d,env.optics,np.random.default_rng(453))
                    truth=float(((marker-origin)@axes)[0])
                    box_estimate=.070/max(detection.height,1e-9) if detection else None
                    tag_depth=float(red_optical[0])
                    for condition in ("clean","blur","partial_occlusion"):
                        sample=image.copy()
                        if condition=="blur":
                            sample=cv.GaussianBlur(sample,(5,5),1.2)
                        elif condition=="partial_occlusion":
                            lo=np.floor(uv.min(axis=0)).astype(int)
                            hi=np.ceil(uv.max(axis=0)).astype(int)
                            cv.rectangle(sample,tuple(lo), (int(lo[0]+.30*(hi[0]-lo[0])),int(hi[1])),236,-1)
                        corners,ids,_=detector.detectMarkers(sample)
                        estimated=None
                        if ids is not None and np.any(ids==13):
                            i=int(np.flatnonzero(ids.ravel()==13)[0])
                            ok,_,t=cv.solvePnP(points,corners[i].reshape(4,2),camera,None,flags=cv.SOLVEPNP_IPPE_SQUARE)
                            if ok and np.isfinite(t).all() and t[2,0]>0:
                                estimated=float(t[2,0])
                        rows.append(dict(distance_m=distance,yaw_deg=yaw,pan_rad=pan,tilt_rad=tilt,
                            condition=condition,existing_blue_box_estimate_m=box_estimate,
                            existing_box_depth_truth_m=truth,passive_tag_depth_estimate_m=estimated,
                            passive_tag_front_depth_truth_m=tag_depth,
                            passive_tag_min_edge_px=float(np.min(np.linalg.norm(uv-np.roll(uv,1,axis=0),axis=1)))))
    finally:
        env.close()
    grouped=defaultdict(list)
    for r in rows:
        grouped[(r["condition"],"near" if r["distance_m"]<=1.4 else "far")].append(r)
    stats={}
    for (condition,band),r in grouped.items():
        found=[abs(x["passive_tag_depth_estimate_m"]-x["passive_tag_front_depth_truth_m"])
               for x in r if x["passive_tag_depth_estimate_m"] is not None]
        box=[abs(x["existing_blue_box_estimate_m"]-x["existing_box_depth_truth_m"])
             for x in r if x["existing_blue_box_estimate_m"] is not None]
        stats[f"{condition}/{band}"]=dict(views=len(r),passive_tag_found=len(found),
            passive_tag_absolute_depth_error_m=percentiles(found),existing_box_found=len(box),
            existing_box_absolute_depth_error_m=percentiles(box))
    save(OUT/"monocular.json",dict(hardware_lock_sha256=freeze(),rows=rows,statistics=stats,
        passive_tag_edge_m=tag_side,tag_images="synthetic pinhole/corner rendering at locked camera resolution",
        existing_box="locked fast vision on unchanged blue, clean input for each condition",
        hardware_validation="PENDING_REAL",policy_uses_new_range=False))
    print(stats,flush=True)


if __name__=="__main__":
    main()
