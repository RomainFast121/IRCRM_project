"""
Script written by Claude AI to check the impact of the proxy used for the 19 Aug. 2027 instruments.
"""


import bisect, numpy as np, pandas as pd, datetime as dt
from dateutil.relativedelta import relativedelta, WE

t0 = pd.Timestamp('2026-08-19')
rows = [('SOFR','ON',3.620,'2026-08-20'),('SR1','Aug-26',96.361,'2026-09-01'),('SR1','Sep-26',96.301,'2026-10-01'),
('SR3','Sep-26',96.195,'2026-12-16'),('SR3','Dec-26',96.072,'2027-03-17'),('SR3','Mar-27',96.015,'2027-06-16'),
('SR3','Jun-27',95.999,'2027-09-15'),('OIS','2Y',4.0,'2028-08-21'),('OIS','3Y',4.0,'2029-08-20'),('OIS','5Y',4.04,'2031-08-19'),
('OIS','7Y',4.12,'2033-08-19'),('OIS','10Y',4.24,'2036-08-19'),('OIS','15Y',4.37,'2041-08-19'),('OIS','20Y',4.42,'2046-08-20'),('OIS','30Y',4.4,'2056-08-21')]
df = pd.DataFrame(rows, columns=['type','tenor','quote','maturity']); df['maturity']=pd.to_datetime(df['maturity'])
act360=lambda a,b:(b-a).days/360
act365=lambda a,b:(b-a).days/365
def following(d): return pd.Timestamp(np.busday_offset(np.datetime64(d,'D'),0,roll='following'))
def U(n): return following(t0+relativedelta(years=n))

def build(df):
    insts=[]
    for _,r in df.iterrows():
        if r.type=='SOFR': s,e=t0,r.maturity
        elif r.type=='SR1': s=max(r.maturity+relativedelta(months=-1),t0); e=r.maturity
        elif r.type=='SR3': s=pd.Timestamp(r.maturity+relativedelta(months=-3,day=1,weekday=WE(+3))); e=r.maturity
        else:
            n=int(r.tenor[:-1]); s=t0; e=r.maturity
        insts.append(dict(type=r.type,tenor=r.tenor,quote=r.quote,start=pd.Timestamp(s),end=pd.Timestamp(e),
                          pay=[U(k+1) for k in range(int(r.tenor[:-1]))] if r.type=='OIS' else None))
    return insts

def bootstrap(insts, bump_L1=0.0, mode='simple'):
    P={t0:1.0}; Z={}; sw={}
    for i in insts:
        if i['type']=='OIS': sw[i['end']]=i['quote']/100; continue
        s,e=i['start'],i['end']
        if s not in P:
            k=sorted(P); idx=bisect.bisect_left(k,s); t1,t2=k[idx-1],k[idx]
            w=act360(t1,s)/act360(t1,t2); P[s]=float(np.exp(np.log(P[t1])+w*(np.log(P[t2])-np.log(P[t1]))))
        R=(100-i['quote'])/100 if i['type'] in('SR1','SR3') else i['quote']/100
        P[e]=P[s]/(1+R*act360(s,e)); Z[e]=(1/P[e]-1)/act360(t0,e)
    Us=[t0]+[i for i in insts if i['type']=='OIS'][-1]['pay']
    U1=Us[1]; k=sorted(Z); idx=bisect.bisect_left(k,U1); t1,t2=k[idx-1],k[idx]; w=act360(t1,U1)/act360(t1,t2)
    if mode=='simple':
        L=(1-w)*Z[t1]+w*Z[t2]+bump_L1; P[U1]=1/(1+L*act360(t0,U1))
    else:  # log-linear on discount factors
        P[U1]=float(np.exp((1-w)*np.log(P[t1])+w*np.log(P[t2]))/(1+bump_L1*act360(t0,U1)))
    ss=sorted(sw); ann=act360(Us[0],Us[1])*P[U1]
    for n in range(2,len(Us)):
        Un=Us[n]
        if Un not in sw:
            idx=bisect.bisect_left(ss,Un); t1,t2=ss[idx-1],ss[idx]; w=act360(t1,Un)/act360(t1,t2)
            sw[Un]=(1-w)*sw[t1]+w*sw[t2]
        R=sw[Un]; d=act360(Us[n-1],Un)
        P[Un]=(1-R*ann)/(1+R*d); ann+=d*P[Un]
    return P,Z,sw,Us

def quote(i,P):
    s,e=i['start'],i['end']
    if i['type']=='SOFR': q=(P[s]/P[e]-1)/act360(s,e)
    elif i['type'] in('SR1','SR3'): q=1-(P[s]/P[e]-1)/act360(s,e)
    else:
        pd_=[i['start']]+list(i['pay']); a=sum(act360(pd_[j-1],pd_[j])*P[pd_[j]] for j in range(1,len(pd_)))
        q=(1-P[pd_[-1]])/a
    return 100*q


if __name__ == '__main__':
    # Sensitivity of the OIS curve to the 1Y proxy L(t0, U1) (Exercise 1 e)
    insts = build(df)
    P0, Z, sw, Us = bootstrap(insts)
    P1, *_ = bootstrap(insts, bump_L1=1e-4)          # +1 bp on L(t0,U1)
    P2, *_ = bootstrap(insts, mode='logP')           # log-linear on discount factors
    y = lambda P, d: -np.log(P[d]) / act365(t0, d) * 1e4
    for n in (1, 2, 5, 30):
        d = Us[n]
        print(f'{n:>2}Y  bump: {y(P1,d)-y(P0,d):+.4f} bp   log-DF interp: {y(P2,d)-y(P0,d):+.4f} bp')
