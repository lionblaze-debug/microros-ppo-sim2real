"""Independent environment layer with identical PPO observation/action dimensions."""
from algorithm_v12.diagnose import OUT as V12
from algorithm_v13.curriculum import CourseAuditEnv
from algorithm_v14.fusion import Association

OUT=V12.parent/"algorithm_v14"


class FusionMixin:
    association_version="camera_box_v14"

    def configure(self):
        super().configure()
        if self.association_version=="camera_box_v14":
            self.fusion=Association(self.hw["fusion"],self.chain,self.poses,self.gimbal,self.rotating,self.radar_origin)


class ExperimentEnv(FusionMixin,CourseAuditEnv):
    def step(self,action):
        result=super().step(action)
        result[-1]["distance_confidence"]=float(getattr(self.fusion,"confidence",0.))
        return result
