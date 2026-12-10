"""CPU oracle for experimental/q3_kv.comp. Run with Python 3.10+.
Compile separately with glslc crates/nextora-engine/shaders/experimental/q3_kv.comp.
Hardware acceptance requires matching individual packed rows and attention output.
"""
import math
import random
import struct
import unittest


def pack(row):
    if not row or any(not math.isfinite(v) or abs(v)>196512 for v in row):
        raise ValueError("unsupported row")
    result = bytearray()
    for start in range(0,len(row),128):
        x = list(row[start:start+128])
        x += [0.] * (128-len(x))
        header = struct.pack("<ee", *(max(2**-14,max(map(abs,x[s:s+64]))/3) for s in (0,64)))
        scales = struct.unpack("<ee",header)
        result.extend(header)
        codes = [max(-3,min(3,round(v/scales[i//64]))) & 7 for i,v in enumerate(x)]
        for group in range(0,128,32):
            for b in range(3):
                result.extend(struct.pack("<I",sum(((c>>b)&1)<<l for l,c in enumerate(codes[group:group+32]))))
    return result


def read(cache,width,token,index):
    if width<=0 or not 0<=index<width or token<0:
        raise ValueError("invalid coordinate")
    off = (token*((width+127)//128)+index//128)*52
    scale = struct.unpack_from("<e",cache,off+2*((index//64)%2))[0]
    x,y,z = struct.unpack_from("<III",cache,off+4+12*((index//32)%4))
    shift = index%32
    return scale*(((x>>shift)&1)+2*((y>>shift)&1)-4*((z>>shift)&1))


class Q3Tests(unittest.TestCase):
    def test_planes(self):
        x=[-3,-2,-1,0,1,2,3]*5
        self.assertEqual([read(pack(x),len(x),0,i) for i in range(len(x))],x)

    def test_tails_and_token_addressing(self):
        rng=random.Random(382)
        for width in [1,31,32,33,63,64,65,96,127,128,129,513]:
            rows=[[rng.uniform(-1,1)*(1+i//64) for i in range(width)] for _ in range(4)]
            data=b"".join(map(pack,rows))
            self.assertEqual(len(data),4*52*((width+127)//128))
            for t,row in enumerate(rows):
                for i,x in enumerate(row):
                    peak=max(map(abs,row[64*(i//64):64*(i//64+1)]))
                    self.assertLessEqual(abs(read(data,width,t,i)-x),max(2**-14,peak/3)*0.501)

    def test_invalid_and_small(self):
        for row in ([],[math.nan],[math.inf],[196513]):
            with self.assertRaises(ValueError): pack(row)
        self.assertEqual(read(pack([1e-10]),1,0,0),0)

    def test_grouped_attention(self):
        k=pack([3,0,-3,0])+pack([-3,0,3,0])
        v=pack([1,2,3,0])+pack([3,2,1,0])
        for h in range(4):
            offset=(h//2)*2
            weights=[math.exp(read(k,4,t,offset)/math.sqrt(2)) for t in range(2)]
            actual=sum(w*read(v,4,t,offset) for t,w in enumerate(weights))/sum(weights)
            self.assertAlmostEqual(actual,1+2/(1+math.exp(6/math.sqrt(2))))


if __name__ == "__main__":
    unittest.main()
