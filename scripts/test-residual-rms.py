"""Compare persistent-workgroup scheduling with separate residual and RMS passes.
Compile with glslc crates/nextora-engine/shaders/experimental/residual_rms.comp.
This reference checks the arithmetic and disjoint row ownership, not GPU speed.
"""
import math
import random
import unittest


def fused(residual,update,weight,groups,eps=1e-6):
    width=len(weight)
    if (groups<=0 or not math.isfinite(eps) or eps<=0 or width<=0 or
            len(residual)!=len(update) or not residual or len(residual)%width):
        raise ValueError("invalid shape or dispatch")
    rows=len(residual)//width
    result=[None]*len(residual)
    for group in range(groups):
        for row in range(group,rows,groups):
            begin=row*width
            squares=[0.]*128
            for lane in range(128):
                for col in range(lane,width,128):
                    i=begin+col
                    residual[i]+=update[i]
                    squares[lane]+=residual[i]**2
            for d in (64,32,16,8,4,2,1):
                for i in range(d):
                    squares[i]+=squares[i+d]
            if not math.isfinite(squares[0]): raise ValueError("nonfinite norm")
            inv=1/math.sqrt(squares[0]/width+eps)
            for i in range(width):
                j=begin+i
                if result[j] is not None: raise AssertionError("row overlap")
                result[j]=residual[j]*inv*weight[i]
                if not math.isfinite(result[j]): raise ValueError("nonfinite output")
    if None in result: raise AssertionError("row gap")
    return result


class ResidualTests(unittest.TestCase):
    def test_row_reuse_and_tail_lanes(self):
        rng=random.Random(122)
        for width in [1,63,127,128,129,511,4096]:
            for rows,groups in [(1,1),(9,1),(7,3),(5,8)]:
                a=[rng.uniform(-1,1) for _ in range(rows*width)]
                b=[rng.uniform(-1,1) for _ in a]
                weight=[rng.random() for _ in range(width)]
                summed=[x+y for x,y in zip(a,b)]
                reference=[]
                for start in range(0,len(a),width):
                    row=summed[start:start+width]
                    rms=math.sqrt(math.fsum(v*v for v in row)/width+1e-6)
                    reference.extend(x*w/rms for x,w in zip(row,weight))
                result=fused(a,b,weight,groups)
                self.assertEqual(summed,a)
                self.assertLess(max(abs(x-y) for x,y in zip(result,reference)),1e-12)

    def test_cancellation(self):
        a=[2.]*256
        self.assertEqual(fused(a,[-2.]*256,[1.]*128,1),[0.]*256)
        self.assertEqual(a,[0.]*256)

    def test_guards(self):
        for args in (([1],[1],[1],0),([1],[1],[1,1],1),([1],[1],[1],1,0),
                     ([math.inf],[1],[1],1),([1],[1],[math.nan],1)):
            with self.assertRaises(ValueError): fused(*args)


if __name__=="__main__":
    unittest.main()
