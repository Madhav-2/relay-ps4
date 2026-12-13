"""One-boundary memory feasibility estimator. All sizes are bytes."""
import json
import sys
def plan(spec):
    def size(n):
        if type(n) is not int or n<0:
            raise ValueError("Expected nonnegative integer bytes")
        return n
    ctx=size(spec['context'])
    if not ctx: raise ValueError("Empty context")
    rows=spec['layers']
    def total(side, layers):
        device=spec[side]
        return sum(size(device[key]) for key in ('fixed_weights','scratch','reserve'))+sum(
            size(layer[side]['weights'])+size(layer[side]['kv_per_token'])*ctx+
            size(layer[side]['recurrent']) for layer in layers)
    a,b=[size(spec[s]['budget']) for s in ('mac','ps4')]
    fits=[]
    for cut in range(1,len(rows)):
        x,y=total('mac',rows[:cut]),total('ps4',rows[cut:])
        if x<=a and y<=b and a and b:
            fits.append((min((a-x)/a,(b-y)/b),cut,x,y))
    if not fits: return {'feasible':False}
    margin,cut,x,y=max(fits)
    return dict(feasible=True,mac_end_exclusive=cut,ps4_start=cut,mac_bytes=x,ps4_bytes=y,min_free_fraction=margin)
if __name__=='__main__':
    with open(sys.argv[1]) as f:print(json.dumps(plan(json.load(f)),indent=2))
