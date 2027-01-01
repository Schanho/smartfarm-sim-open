"""out/scenes/strawberry_hidden.usda: strawberry_lite plus two plants that exist twice, as they are (_a) and with the covering fresh leaves turned aside (_b).
The camera file switches between the two states ("show" / "hide"). Shows an old leaf inside the canopy; the physical version is sfgym task "hidden_old_leaf".
Leaves are only rotated about their base here, they do not bend and do not collide."""
import json, os
import numpy as np
from pxr import Usd,UsdGeom,Sdf,Gf
R=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'out/'); S=R+'scenes/strawberry_lite.usda'; PLD=R+'strawberry/plants/'; OUTS=R+'scenes/strawberry_hidden.usda'
os.path.exists(OUTS) and os.remove(OUTS); src=Usd.Stage.Open(S); src.GetRootLayer().Export(OUTS); st=Usd.Stage.Open(OUTS); az=lambda o:np.arctan2(o['path'][-1][0]-o['path'][0][0],-(o['path'][-1][1]-o['path'][0][1])); C={}
allp=[p for p in st.GetPrimAtPath('/World/plants_04').GetChildren() if p.GetName().endswith('_0')and 'plant_' in p.GetMetadata('references').prependedItems[0].assetPath]
for tag,V,ORG,X in(('mid',8,'old_leaf_51',13.4),('high',14,'old_leaf_52',17.0)):
    L=json.load(open(PLD+f'plant_{V:02d}_lod1.json')); D={o['name']:o for o in L}; tgt=D[ORG]; at=az(tgt); part=PLD+f'parted_{V:02d}.usda'; os.path.exists(part) and os.remove(part)
    s2=Usd.Stage.CreateNew(part); UsdGeom.SetStageUpAxis(s2,'Z'); UsdGeom.SetStageMetersPerUnit(s2,1.0); r=s2.DefinePrim('/plant','Xform'); s2.SetDefaultPrim(r); r.GetReferences().AddReference(f'./plant_{V:02d}_lod1.usdc')
    for c in tgt['covered_by']:
        a=az(D[c]); d=(a-at+np.pi)%(2*np.pi)-np.pi; sg=1 if d>=0 else -1; turn=sg*max(0,1.25-abs(d)*.75); a2=a+turn; ax=Gf.Vec3d(float(np.cos(a2)),float(np.sin(a2)),0); rot=Gf.Rotation(Gf.Vec3d(0,0,1),float(np.degrees(turn)))*Gf.Rotation(ax,16.0); UsdGeom.Xformable(s2.OverridePrim('/plant/'+c)).AddOrientOp().Set(Gf.Quatf(rot.GetQuat()))
    s2.GetRootLayer().Save(); p=min(allp,key=lambda p:abs(p.GetAttribute('xformOp:translate').Get()[0]-X)); t=p.GetAttribute('xformOp:translate').Get(); yaw=p.GetAttribute('xformOp:rotateXYZ').Get(); p.SetActive(False); names=[]
    for w,f in(('a',f'plant_{V:02d}_lod1.usdc'),('b',f'parted_{V:02d}.usda')):
        q=UsdGeom.Xform.Define(st,f'/World/demo_{tag}_{w}'); q.AddTranslateOp().Set(Gf.Vec3d(t)); q.GetPrim().GetReferences().AddReference('../strawberry/plants/'+f); q.GetPrim().SetInstanceable(True); names.append(str(q.GetPath()))
    c=np.array(tgt['path'][-1])+np.array(t); x,y,h=c[0],c[1],t[2]
    for w in(0,1):
        sw=dict(show=[names[w]],hide=[names[1-w]]); C[f'{tag}_{"ab"[w]}']=dict(eye=[x-.10,y-.40,h+.40],target=[x,y-.01,h+.05],hfov=60,ev=12.0,fstop=1200,focus=.52,**sw); C[f'{tag}low_{"ab"[w]}']=dict(eye=[x+.10,y-.44,h+.19],target=[x,y,h+.05],hfov=58,ev=11.8,fstop=1200,focus=.48,**sw)
st.GetRootLayer().Save(); json.dump(C,open(OUTS.replace('.usda','_cams.json'),'w'),indent=1); print(list(C),c)
