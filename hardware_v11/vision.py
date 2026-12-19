from dataclasses import dataclass
import sys

import mujoco
import numpy as np

from hardware_v11.model import PACKAGE
from sensors.lidar import RAY_GROUP

OPTICAL_XY = np.array([[0,0,1],[-1,0,0],[0,-1,0]],dtype=float)


@dataclass(frozen=True)
class ImageDetection:
    horizontal: float
    vertical: float
    width: float
    height: float
    box: tuple

    def unit_ray(self):
        ray = np.array([1.,self.horizontal,self.vertical])
        return ray/np.linalg.norm(ray)


class Vision:
    def __init__(self,cfg,mode,marker):
        self.cfg,self.mode,self.marker = cfg,mode,marker
        self.width,self.height = cfg["width"],cfg["height"]
        self.f = self.height/(2*np.tan(np.radians(cfg["vfov_deg"])/2))
        self.renderer = None
        self.image = None
        self.samples = np.array([[x,y,z] for x in (-1,-.5,0,.5,1)
              for y in (-1,-.5,0,.5,1) for z in (-1,-.5,0,.5,1)
              if max(abs(x),abs(y),abs(z))==1])*.995
        self.cv = None

    def detection(self,box,noise):
        x0,y0,x1,y1 = box
        return ImageDetection((self.width/2-(x0+x1)/2)/self.f+noise[0],
                              (self.height/2-(y0+y1)/2)/self.f+noise[1],
                              (x1-x0)/self.f,(y1-y0)/self.f,tuple(map(float,box)))

    def capture(self,model,data,site,rng):
        noise = rng.normal(0,self.cfg["angle_sigma"],2)
        if self.mode=="rendered":
            return self.render(model,data,noise)
        origin = data.site_xpos[site]
        cam = data.site_xmat[site].reshape(3,3)
        marker = self.marker
        points = ((self.samples*model.geom_size[marker])@data.geom_xmat[marker].reshape(3,3).T
                  + data.geom_xpos[marker]-origin)
        length = np.linalg.norm(points,axis=1)
        camera = points@cam
        good = (camera[:,0]>1e-6)&(length<=self.cfg["range"])
        camera, points, length = camera[good],points[good],length[good]
        if not len(camera):
            return None
        pixels = np.array([self.width/2,self.height/2])-self.f*camera[:,1:]/camera[:,0,None]
        inside = ((pixels>=0)&(pixels<[self.width,self.height])).all(axis=1)
        pixels = pixels[inside]
        if len(pixels)<3:
            return None
        distances = np.empty(len(pixels))
        ids = np.empty(len(pixels),np.int32)
        unit = points[inside]/length[inside,None]
        mujoco.mj_multiRay(model,data,origin,unit.ravel(),RAY_GROUP,True,-1,ids,distances,len(ids),self.cfg["range"])
        pixels = pixels[ids==marker]
        if len(pixels)<3 or np.min(np.ptp(pixels,axis=0))<1.5:
            return None
        return self.detection(np.r_[pixels.min(axis=0),pixels.max(axis=0)],noise)

    def render(self,model,data,noise):
        if self.renderer is None:
            sys.path.insert(0,str(PACKAGE/"vendor"))
            import cv2
            self.cv = cv2
            self.renderer = mujoco.Renderer(model,height=self.height,width=self.width)
        options = mujoco.MjvOption()
        options.geomgroup[1] = 0
        options.geomgroup[3] = 1
        previous_far = model.vis.map.zfar
        model.vis.map.zfar = self.cfg["range"]/model.stat.extent
        try:
            self.renderer.update_scene(data,camera="onboard",scene_option=options)
        finally:
            model.vis.map.zfar = previous_far
        self.image = self.renderer.render()
        cv = self.cv
        hsv = cv.cvtColor(self.image,cv.COLOR_RGB2HSV)
        mask = cv.inRange(hsv,np.asarray(self.cfg["hsv_low"]),np.asarray(self.cfg["hsv_high"]))
        contours,_ = cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        target = max(contours,key=cv.contourArea)
        if cv.contourArea(target)<4:
            return None
        x,y,w,h = cv.boundingRect(target)
        return self.detection((x,y,x+w,y+h),noise)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
