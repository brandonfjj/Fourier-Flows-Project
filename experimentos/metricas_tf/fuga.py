"""fuga.py -- Regresion lineal de L4Vc(t+1) con las entradas de t (ent. -> prueba por bloques): mide cuanto filtran otros canales."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import particion as P
x=P.cargar_real(); xn,mn,mx=P.minmax_timegan(x)
se,sp=P.inicios_ventanas()
def pares(inic):
    w=P.ventanas(xn,inic); return w[:,:-1,:].reshape(-1,20), w[:,1:,19].reshape(-1)   # entrada t, objetivo t+1
Xa,ya=pares(se); Xb,yb=pares(sp)
C=P.CANALES; i=lambda n:C.index(n)
def r(drop,nombre):
    k=[j for j in range(19) if j not in drop]
    A=np.c_[Xa[:,k],np.ones(len(Xa))]; w=np.linalg.lstsq(A,ya,rcond=None)[0]
    pred=np.c_[Xb[:,k],np.ones(len(Xb))].dot(w)
    mae=np.abs(pred-yb).mean(); print("%-42s n_in=%2d  MAE lineal (prueba)=%.5f"%(nombre,len(k),mae))
print("persistencia (y[t]):  MAE=%.5f"%np.abs(Xb[:,19]-yb).mean())
print("media de entren.:     MAE=%.5f"%np.abs(ya.mean()-yb).mean())

n=lambda *a:[i(x) for x in a]
r(n("L4Ic_FLT","L4In_FLT","BUS10Vc","L2Vc_FLT","L2Ic_FLT","BUS14Vc"),"sin toda la fase c (BUS10,BUS14,L2,L4) + L4In")
r(n("L4Ic_FLT","L4In_FLT","BUS10Vc","L2Vc_FLT","L2Ic_FLT","BUS14Vc","L2In_FLT"),"  idem + L2In")
r(n("L4Ic_FLT","L4In_FLT","BUS10Vc","L2Vc_FLT","L2Ic_FLT","BUS14Vc","L2In_FLT","L4Ib_FLT","L4Vb_FLT"),"  idem + L4Vb, L4Ib")
r(n("L4Ic_FLT","L4In_FLT","BUS10Vc","L2Vc_FLT","L2Ic_FLT","BUS14Vc","L2In_FLT","L4Ib_FLT","L4Vb_FLT","BUS10Vb","BUS14Vb","L2Vb_FLT","L2Ib_FLT"),"  idem + todo fase b")
print("(MAE con solo unas pocas entradas; la media da 0.285)")
