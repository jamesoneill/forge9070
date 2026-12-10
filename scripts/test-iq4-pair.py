"""Check the IQ4_NL candidate's byte offsets, nibble order and lane mapping.
Compile separately with glslc crates/nextora-engine/shaders/experimental/iq4_nl_pair.comp.
The CPU oracle cannot establish numerical parity on the target GPU.
"""
import random
import re
import struct
import unittest
from pathlib import Path

TABLE=(-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113)
ROOT=Path(__file__).resolve().parents[1]/"crates/nextora-engine"


def paired(data,base,x):
    if len(x)==0 or len(x)%32 or base<0 or base+18*(len(x)//32)>len(data):
        raise ValueError("bad IQ4_NL geometry")
    padded=data+b"\0"*((-len(data))%4)
    words=struct.unpack(f"<{len(padded)//4}I",padded)
    def load(i):
        return words[i//4]>>(8*(i%4)) & 255
    sums=[0.]*128
    for lane in range(128):
        for b in range(lane//16,len(x)//32,8):
            start=base+b*18
            scale=struct.unpack("<e",bytes([load(start),load(start+1)]))[0]
            codes=load(start+2+lane%16)
            i=b*32+lane%16
            sums[lane]+=scale*(TABLE[codes&15]*x[i]+TABLE[codes>>4]*x[i+16])
    return sum(sums)


class Tests(unittest.TestCase):
    def test_codebook(self):
        shader=(ROOT/"shaders/experimental/iq4_nl_pair.comp").read_text()
        codes=re.search(r"codebook\[16\]=int\[16\]\(([^)]+)\)",shader).group(1)
        self.assertEqual(tuple(map(int,codes.split(","))),TABLE)

    def test_nibbles(self):
        raw=struct.pack("<e",-0.5)+bytes(i|((15-i)<<4) for i in range(16))
        for i in range(32):
            x=[0]*32
            x[i]=1
            self.assertEqual(paired(raw,0,x),-0.5*TABLE[i if i<16 else 31-i])

    def test_offsets_and_rows(self):
        rng=random.Random(9070)
        for blocks in (1,2,7,8,9,32,65):
            rows=[]
            expected=[]
            x=[rng.randrange(-8,9)/8 for _ in range(blocks*32)]
            for row in range(3):
                codes=[rng.randrange(16) for _ in x]
                scales=[rng.randrange(-8,9)/8 for _ in range(blocks)]
                expected.append(sum(v*TABLE[codes[i]]*scales[i//32] for i,v in enumerate(x)))
                for b,scale in enumerate(scales):
                    i=b*32
                    rows.append(struct.pack("<e",scale)+bytes(codes[j]+16*codes[j+16] for j in range(i,i+16)))
            for offset in range(4):
                data=bytes(offset)+b"".join(rows)
                for row,reference in enumerate(expected):
                    self.assertEqual(paired(data,offset+18*blocks*row,x),reference)

    def test_invalid(self):
        for length in (0,31,32,33):
            with self.assertRaises(ValueError): paired(bytes(17),0,[0]*length)


if __name__=="__main__":
    unittest.main()
