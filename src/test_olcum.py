import sys; sys.path.insert(0, __import__("os").path.dirname(__file__))
import numpy as np
from olcum import iou, esle, ap_hesapla
assert abs(iou([[0,0,10,10]],[[5,0,15,10]])[0,0]-1/3)<1e-9
assert iou([[0,0,1,1]],[[2,2,3,3]])[0,0]==0
# iki tahmin aynı GT'ye: yüksek skorlu TP, diğeri FP
tp,s,u,_=esle([[0,0,10,10],[0,0,10,9]],[0.6,0.9],[[0,0,10,10]])
assert list(tp)==[1,0] and list(s)==[0.9,0.6], (tp,s)
ap,_,_=ap_hesapla(np.array([1,0,1]),np.array([.9,.8,.7]),2); assert abs(ap-(0.5*1+0.5*2/3))<1e-9, ap
print("testler geçti")
