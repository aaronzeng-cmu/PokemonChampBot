"""Finite integer bins for isolated chance-law proofs, never battle samples."""
from fractions import Fraction
N=1<<32
WIDTHS=(1,2,3,4,8,9,10,16,24,27,81,100,243,729)
COUNTERS=(3,9,27,81,243,729)
def integer(x,lo,hi):return type(x) is int and lo<=x<=hi
def bins(width):
    if not integer(width,1,729):raise ValueError('Bounded positive integer width required')
    return [{'value':k,'lower':(k*N+width-1)//width,'upper':((k+1)*N+width-1)//width} for k in range(width)]
def verify_partition(width,rows):
    if rows!=bins(width):raise ValueError('Integer bin boundary changed')
    if rows[0]['lower']!=0 or rows[-1]['upper']!=N:raise ValueError('Word domain not covered')
    for i,row in enumerate(rows):
        a,b=row['lower'],row['upper']
        if a>=b or a*width//N!=i or (b-1)*width//N!=i or i and a!=rows[i-1]['upper']:raise ValueError('Gap or mapping disagreement')
    return sum(r['upper']-r['lower'] for r in rows)
def success_count(numerator,denominator):
    if not integer(denominator,1,729) or not integer(numerator,0,denominator):raise ValueError('Integer chance ratio required')
    return (numerator*N+denominator-1)//denominator
def probes():
    result=[]
    for width in WIDTHS:
        rows=bins(width);verify_partition(width,rows)
        words={0,N-1}
        for r in rows:
            words.update(w for w in (r['lower']-1,r['lower'],r['upper']-1,r['upper']) if 0<=w<N)
        nums=[1] if width!=100 else [0,1,10,20,30,50,70,80,90,95,100]
        if width==10:nums=[1,3]
        for word in sorted(words):
            for start in (0,7):result.append({'word':word,'width':width,'from':start,'expected':start+word*width//N,'chance':[{'numerator':v,'expected':word<success_count(v,width)} for v in nums]})
    return result
def reachability():
    p=Fraction(1);result=[]
    for counter in COUNTERS:
        result.append({'counter':counter,'uninterrupted_sequence_reach_probability':[p.numerator,p.denominator],'nominal_sequences_for_64_eligible':float(64/p),'assumption':'Ideal independent uniform words; one fresh uninterrupted Protect sequence, all moves eligible, no paralysis/faint/switch/expiry/PP interruption; not a Gen5 IID or full-game reachability proof'})
        p*=Fraction(success_count(1,counter),N)
    return result
