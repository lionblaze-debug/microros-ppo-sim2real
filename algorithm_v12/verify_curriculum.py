"""Reproduce wrapper shadowing and verify actual MuJoCo obstacle activation."""
import numpy as np

from algorithm_v12.diagnose import OUT, save
from algorithm_v12.train import vector


def main():
    env = vector(779001,False)
    try:
        env.set_attr("level",3)
        env.reset()
        shadow = env.get_attr("level")
        actual = env.env_method("course_geometry")
        assert shadow==[3]*4 and actual==[dict(level=1,obstacles=0)]*4
        fixed=[]
        for level,count in ((1,0),(2,0),(3,2),(4,6)):
            assert env.env_method("set_course_level",level)==[level]*4
            env.reset()
            state=env.env_method("course_geometry")
            assert state==[dict(level=level,obstacles=count)]*4
            _,_,_,info=env.step(np.zeros((4,2),np.float32))
            assert all(i["curriculum_level"]==level for i in info)
            fixed.append(state)
    finally:
        env.close()
    save(OUT/"curriculum_validation.json",dict(status="PASS",legacy_wrapper_value=shadow,
        legacy_base_geometry=actual,corrected_base_geometry=fixed))


if __name__=="__main__":
    main()
