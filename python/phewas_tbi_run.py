"""PheWAS-MR: pull 5 deCODE LGALS3 instruments from harmonised GWAS Catalog files via
remote tabix, harmonize alleles, IVW per trait, BH FDR."""
import os, sys, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tbi_remote import http_get, parse_tbi, fetch_region, get_header
import pandas as pd
import numpy as np
from scipy.stats import norm

BASE = r"C:\Users\19367\Desktop\小胶质细胞脂滴累积（LDAM）联合铁死亡在海马起源颞叶癫痫中的生信研究"
RES = os.path.join(BASE, 'results', '47_PheWAS_MR')
os.makedirs(os.path.join(RES, 'hits'), exist_ok=True)

TRAITS = {
 'AD':      'https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST90027001-GCST90028000/GCST90027158/harmonised/35379992-GCST90027158-MONDO_0004975.h.tsv.gz',
 'PD':      'https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST009001-GCST010000/GCST009325/harmonised/GCST009325.h.tsv.gz',
 'Stroke':  'https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST005001-GCST006000/GCST005838/harmonised/29531354-GCST005838-EFO_0000712.h.tsv.gz',
 'CAD':     'https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST003001-GCST004000/GCST003116/harmonised/26343387-GCST003116-EFO_0000378.h.tsv.gz',
 'T2D':     'https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST007001-GCST008000/GCST007518/harmonised/29632382-GCST007518-EFO_0001360.h.tsv.gz',
 'IBD':     'https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST004001-GCST005000/GCST004131/harmonised/28067908-GCST004131-EFO_0003767.h.tsv.gz',
 'RA':      'https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST002001-GCST003000/GCST002318/harmonised/24390342-GCST002318-EFO_0000685.h.tsv.gz',
 'MS':      'https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST005001-GCST006000/GCST005531/harmonised/24076602-GCST005531-EFO_0003885.h.tsv.gz',
 'NAFLD':   'https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST90091001-GCST90092000/GCST90091033/harmonised/34841290-GCST90091033-EFO_0003095.h.tsv.gz',
}

# exposure instruments (deCODE 3066_12_1; effect wrt effect_allele)
INST = [
 dict(SNP='rs12587740', EA='C', OA='T', bx=-0.1978, sx=0.042337),
 dict(SNP='rs17832311', EA='G', OA='A', bx=-0.2674, sx=0.042949),
 dict(SNP='rs35070799', EA='C', OA='T', bx=-0.6296, sx=0.076186),
 dict(SNP='rs4142763',  EA='G', OA='A', bx=-0.2058, sx=0.044691),
 dict(SNP='rs6101628',  EA='A', OA='C', bx= 0.8681, sx=0.179322),
]
POS = json.load(open(os.path.join(RES, 'rsid_grch38.json')))
COMP = {'A':'T','T':'A','C':'G','G':'C'}

def find_col(header, cands):
    for c in cands:
        if c in header: return header.index(c)
    return None

def run_trait(tag, url):
    hdr_line = get_header(url).lstrip('#')
    header = hdr_line.split('\t')
    i_rsid = find_col(header, ['hm_rsid','rsid','SNP','variant_id'])
    i_chrom= find_col(header, ['hm_chrom','chromosome','chr'])
    i_pos  = find_col(header, ['hm_pos','base_pair_location','pos'])
    i_ea   = find_col(header, ['hm_effect_allele','effect_allele'])
    i_oa   = find_col(header, ['hm_other_allele','other_allele'])
    i_b    = find_col(header, ['hm_beta','beta'])
    i_se   = find_col(header, ['hm_standard_error','standard_error','se'])
    i_odds = find_col(header, ['hm_odds_ratio','odds_ratio'])
    i_p    = find_col(header, ['hm_p_value','p_value','pval'])
    tbi = parse_tbi(http_get(url + '.tbi'))
    refs = tbi[0]
    rows = {}
    for rs,(ch,pos) in POS.items():
        lines = fetch_region(url, refs, ch, int(pos)-50000, int(pos)+50000, window=100000)
        if not lines: continue
        for ln in lines:
            f = ln.split('\t')
            if len(f) < len(header)-3: continue
            rid = f[i_rsid] if i_rsid is not None else ''
            if rs not in rid.split(';') and rs != rid: continue
            if i_pos is not None and abs(int(float(f[i_pos]))-int(pos))>2000000: continue
            rows[rs] = f
    return header, rows, dict(i_ea=i_ea,i_oa=i_oa,i_b=i_b,i_se=i_se,i_odds=i_odds,i_p=i_p)

results=[]
for tag,url in TRAITS.items():
    try:
        header, rows, idx = run_trait(tag,url)
        print(tag,'found',len(rows),'of 5')
        json.dump({k:'\t'.join(v) for k,v in rows.items()},
                  open(os.path.join(RES,'hits',tag+'.json'),'w'))
        # harmonize + collect
        bx=[];sx=[];by=[];sy=[];used=[]
        for ins in INST:
            rs=ins['SNP']
            if rs not in rows: continue
            f=rows[rs]
            ea=f[idx['i_ea']].upper(); oa=f[idx['i_oa']].upper()
            b=f[idx['i_b']] if idx['i_b'] is not None else None
            se=f[idx['i_se']] if idx['i_se'] is not None else None
            if (b in ('','NA','NaN',None)) and idx['i_odds'] is not None:
                orv=f[idx['i_odds']]
                if orv not in ('','NA','NaN'):
                    b=str(math.log(float(orv)))
            if b in ('','NA','NaN',None) or se in ('','NA','NaN',None): continue
            b=float(b); se=float(se)
            if ea==ins['EA'] and oa==ins['OA']: by_=b
            elif ea==ins['OA'] and oa==ins['EA']: by_=-b
            elif {ea,oa}=={COMP[ins['EA']],COMP[ins['OA']]}:
                by_= b if ea==COMP[ins['EA']] else -b
            else: continue
            bx.append(ins['bx']); sx.append(ins['sx']); by.append(by_); sy.append(se); used.append(rs)
        if len(bx)>=2:
            w=1/np.array(sy)**2
            b_ivw=float(np.sum(w*np.array(by)/np.array(bx))/np.sum(w/(np.array(bx)**2)))
            se_ivw=float(np.sqrt(1/np.sum(w/(np.array(bx)**2))))
            z=b_ivw/se_ivw; p=float(2*norm.sf(abs(z)))
            results.append(dict(trait=tag,nIV=len(bx),snps=';'.join(used),b=b_ivw,se=se_ivw,p=p,
                                OR=math.exp(b_ivw),lo=math.exp(b_ivw-1.96*se_ivw),hi=math.exp(b_ivw+1.96*se_ivw)))
            print(' ',tag,'IVW OR=%.4f (%.4f-%.4f) P=%.3g nIV=%d'%(math.exp(b_ivw),math.exp(b_ivw-1.96*se_ivw),math.exp(b_ivw+1.96*se_ivw),p,len(bx)))
        elif len(bx)==1:
            b=by[0]/bx[0]; se=sy[0]/abs(bx[0]); z=b/se; p=float(2*norm.sf(abs(z)))
            results.append(dict(trait=tag,nIV=1,snps=used[0],b=b,se=se,p=p,OR=math.exp(b),lo=math.exp(b-1.96*se),hi=math.exp(b+1.96*se)))
            print(' ',tag,'Wald OR=%.4f P=%.3g'%(math.exp(b),p))
        else:
            print(' ',tag,'no usable SNPs')
    except Exception as e:
        print(tag,'ERROR',str(e)[:200])

df=pd.DataFrame(results)
if len(df):
    ps=np.sort(df['p'].values); m=len(ps)
    qs=np.empty(m); 
    order=df['p'].argsort().values
    q=ps*m/(np.arange(m)+1); q=np.minimum.accumulate(q[::-1])[::-1]
    df['q']=np.empty(len(df)); df.loc[df.index[order],'q']=q
    df.to_csv(os.path.join(RES,'phewas_results.csv'),index=False)
    print(df.to_string(index=False))
