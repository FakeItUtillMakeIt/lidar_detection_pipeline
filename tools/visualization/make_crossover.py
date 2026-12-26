"""Generate the original compact crossover GLB. Metres, glTF Y up, -Z forward."""
import json
import math
from pathlib import Path
import struct
import numpy as np

out = Path(__file__).resolve().parents[2]/"assets/reality/crossover.glb"
out.parent.mkdir(exist_ok=True, parents=True)
data = bytearray()
doc = dict(asset={"version":"2.0"}, scenes=[{"nodes":[]}], scene=0, nodes=[],
           meshes=[], materials=[], accessors=[], bufferViews=[])
materials = {}
for name, rgb, metal, rough in [
    ("pearl", "c0cbd5", .56, .26), ("trim", "181e25", .22, .38),
    ("tire", "191a1e", .04, .83), ("glass", "172331", .62, .14),
    ("alloy", "95a0aa", .8, .29), ("garnish", "40111c", .35, .2),
    ("tail", "ef162e", .05, .3), ("head", "deefff", .18, .15),
    ("reflector", "b5121e", .22, .21)]:
    materials[name] = len(doc["materials"])
    color = [(c/255)**2.2 for c in bytes.fromhex(rgb)]
    doc["materials"].append(dict(name=name, doubleSided=True,
        pbrMetallicRoughness=dict(baseColorFactor=color+[1], metallicFactor=metal,
                                  roughnessFactor=rough),
        emissiveFactor=color if name in ("tail","head") else [0,0,0]))


def accessor(a, kind):
    offset = len(data)
    data.extend(a.tobytes())
    doc["bufferViews"].append(dict(buffer=0, byteOffset=offset, byteLength=a.nbytes))
    doc["accessors"].append(dict(bufferView=len(doc["bufferViews"])-1,
        componentType=5126 if kind=="VEC3" else 5125, count=len(a), type=kind,
        min=a.min(0).reshape(-1).tolist(), max=a.max(0).reshape(-1).tolist()))
    return len(doc["accessors"])-1


def strip(mat, rows, closed=False, part="body"):
    verts = np.array(rows, "<f4")
    h,w,_ = verts.shape
    verts = verts.reshape(-1,3)[:,[1,2,0]] * np.array([-1,1,-1], "<f4")
    idx = []
    for i in range(h-1):
        for j in range(w if closed else w-1):
            a,b = i*w+j,i*w+(j+1)%w
            idx.extend([a,b,a+w,b,b+w,a+w])
    n = len(doc["nodes"])
    doc["scenes"][0]["nodes"].append(n)
    doc["nodes"].append(dict(mesh=n, name=f"{part}_{mat}_{n}"))
    prim = dict(attributes={"POSITION":accessor(verts,"VEC3")},
                indices=accessor(np.array(idx,"<u4"),"SCALAR"), material=materials[mat])
    doc["meshes"].append(dict(primitives=[prim]))


def ring(a,b,w,h,p=4.8):
    def power(v):
        return math.copysign(abs(v)**(2/p),v)
    return [((a+b)/2+(b-a)/2*power(math.cos(t)), w*power(math.sin(t)), h)
            for t in np.arange(64)*math.pi/32]


def body(mat,*rows):
    strip(mat,[ring(*r) for r in rows],True)


body("trim",(-2,2,.81,.16),(-2.23,2.25,.90,.25),(-2.29,2.28,.935,.38))
body("pearl",(-2.29,2.28,.935,.38),(-2.32,2.31,.94,.45),
     (-2.32,2.32,.95,.49),(-2.28,2.32,.965,.59),(-2.26,2.28,.974,.73),
     (-2.258,2.24,.97,.82),(-2.24,2.18,.957,.89),(-2.20,1.94,.94,.96),
     (-2.14,1.24,.906,1.03),(-2.12,1.11,.898,1.05))
body("trim",(-2.13,1.12,.903,1.04),(-2.105,1.095,.895,1.073))
body("glass",(-2.105,1.095,.895,1.073),(-1.96,.88,.866,1.23),
     (-1.63,.44,.79,1.48),(-1.56,.36,.76,1.515))
body("pearl",(-1.57,.38,.78,1.5),(-1.53,.36,.755,1.55),
     (-1.44,.25,.68,1.58),(-1.27,.09,.48,1.60),(-.6,-.59,.004,1.61))
body("glass",(-1.43,.22,.673,1.584),(-1.28,.07,.49,1.604),(-.62,-.61,.004,1.615))
body("trim",(-1.82,-1.38,.715,1.48),(-1.87,-1.36,.74,1.52))
body("pearl",(-1.87,-1.36,.74,1.52),(-1.84,-1.37,.73,1.56),(-1.62,-1.39,.69,1.57))


def band(mat,x,y0,y1,z,h,bend=0,rise=0):
    strip(mat,[[(x+bend*y**4,y,z+i*h+rise*y*y) for y in np.linspace(y0,y1,32)]
               for i in (0,1)])


band("garnish",-2.28,-.9,.9,.742,.103,.346,.063)
band("tail",-2.29,-.89,.89,.80,.023,.346,.063)
band("trim",-2.335,-.31,.31,.452,.159,.02)
band("alloy",-2.34,-.251,.251,.475,.114)
band("trim",-2.345,-.196,.196,.526,.014)
band("trim",-2.321,-.78,.78,.31,.135,.18)
band("alloy",-2.33,-.76,.76,.297,.022,.18)
band("tail",-1.87,-.33,.33,1.495,.016)
for sign in (-1,1):
    band("tail",-2.30,sign*.57,sign*.886,.76,.038,.346,.063)
    band("reflector",-2.345,sign*.62,sign*.81,.428,.024,.235,.045)
    band("head",2.30,sign*.42,sign*.87,.75,.045,-.4,.043)
    for x,z,X,Z,w in [(-1.69,1.04,-1.38,1.51,.13),
                      (-.32,1.04,-.33,1.51,.095),(.99,1.04,.31,1.51,.074)]:
        strip("trim" if x<0 else "pearl", [[(x,sign*.907,z),(x+w,sign*.907,z)],
            [(X,sign*.78,Z),(X+w,sign*.78,Z)]])
    for x in (-1.22,.09):
        strip("trim",[[(x,sign*.971,h),(x+.165,sign*.971,h)] for h in (.867,.89)])
    for mat,z0,z1 in [("trim",1.03,1.095),("pearl",1.095,1.135)]:
        strip(mat,[[(x,y+sign*.999,z) for x,y,z in ring(.61,.88,w,h,3)]
                   for h,w in [(z0,.105),(z1,.119),(z1+.01,.01)]], True)
    for x in (-1.42,1.42):
        part = ("front" if x>0 else "rear")+("L" if sign>0 else "R")
        def circle(r,d):
            return [(x+r*math.sin(t),sign*d,.353+r*math.cos(t))
                    for t in np.arange(28)*math.pi/14]
        strip("trim",[circle(.398,.975),circle(.35,.986)],True)
        strip("tire",[circle(.31,.773),circle(.35,.81),circle(.35,.971),
                      circle(.32,.99),circle(.25,.995)],True,part)
        strip("alloy",[circle(.252,.996),circle(.228,.998)],True,part)
        strip("trim",[circle(.23,.997),circle(.001,.997)],True,part)
        for j in range(0,28,4):
            strip("alloy",[circle(.05,1)[j:j+2],circle(.245,1)[j+1:j+3]],False,part)
        strip("alloy",[circle(.065,1.002),circle(.001,1.002)],True,part)

doc["buffers"] = [dict(byteLength=len(data))]
js = json.dumps(doc,separators=(",",":")).encode()
js += b" "*(-len(js)%4)
out.write_bytes(struct.pack("<4sIII4s",b"glTF",2,28+len(js)+len(data),len(js),b"JSON")
                +js+struct.pack("<I4s",len(data),b"BIN\0")+data)
