#!/usr/bin/env python3
"""Exact checks, decentralized tabular learning and deterministic vector figures."""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".local/mpl"))
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["SOURCE_DATE_EPOCH"] = "1704067200"
import hashlib
import itertools as it
import json
from math import comb, factorial, log2, prod
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp

AUTHOR = "Ronak Patel (Avon Labs)"
V, K, REPS = 4, 4, 256
SIZE = V**K
TIMES = [1,2,3,4,5,6,8,10,12,16,24,32,48,64,96,128,192,256,384,512,768]
MODES = {"Slots":1, "Pairs":2, "Tree":4, "Shear":1}
SEED = 271828
DATA, FIG = ROOT / "data", ROOT / "figures"


def words(v,k):
    return list(it.product(range(v), repeat=k))


def occupancy(v,k,b,nmax):
    """Exact integer counts of successful ordered samples in one block."""
    w, p, g = v**b, v**(b-1), k//b
    good = [comb(p,w-j)*v**(w-j) if w-j<=p else 0 for j in range(w+1)]
    surj = [1]+[0]*w
    cdf = []
    for n in range(nmax+1):
        num = sum(a*c for a,c in zip(surj,good))
        cdf.append((num / w**n)**g)
        surj = [0]+[j*(surj[j]+surj[j-1]) for j in range(1,w+1)]
    return cdf


def exact_checks():
    z = sp.Symbol('z')
    reports = []
    for v,k in [(2,3),(3,2)]:
        xs = words(v,k)
        a = np.array(xs)
        dist = (a[:,None]!=a[None,:]).sum(2)
        edge = np.triu(dist==1)
        nodes = [p for i in range(k) for p in words(v,i)]
        pos = {p:j for j,p in enumerate(nodes)}
        codes, penalties, is_product = [], [], []
        for rows in it.product(it.permutations(range(v)), repeat=len(nodes)):
            image = np.array([[rows[pos[x[:i]]][x[i]] for i in range(k)] for x in xs])
            assert len(set(map(tuple,image))) == len(xs)
            loss = int(((image[:,None]!=image[None,:]).sum(2)[edge]-1).sum())
            tied = all(rows[j]==rows[pos[(0,)*len(p)]] for j,p in enumerate(nodes))
            assert (loss==0)==tied
            codes.append((image==a).all(1))
            penalties.append(loss)
            is_product.append(tied)
        assert min(filter(bool,penalties))==2*(k-1)*(v-1)
        assert sum(is_product)==factorial(v)**k
        codes = np.array(codes)
        for b in (1,k):
            p = v**(b-1)
            poly = sp.Poly((z**v+v*z**(v-1))**p,z)
            good = [0]*(v**b+1)
            candidates = codes if b==k else codes[is_product]
            best = len(xs)
            for mask in range(2**len(xs)):
                idx = [i for i in range(len(xs)) if mask>>i&1]
                sample = [xs[i] for i in idx]
                count, mass = 1, 1
                for j in range(0,k,b):
                    seen = {q:{x[j+len(q)] for x in sample if x[j:j+len(q)]==q}
                            for q in nodes if len(q)<b}
                    count *= prod(factorial(v-len(s)) for s in seen.values())
                    mass *= sum(prod(1 if x[i] in seen[x[:i]] else
                                     sp.Rational(1,v-len(seen[x[:i]])) for i in range(b))
                                for x in words(v,b))
                valid = candidates[candidates[:,idx].all(1)]
                assert len(valid)==count and int(valid.sum())==mass*count
                if count==1:
                    best = min(best,len(idx))
                    if b==k:
                        good[len(idx)]+=1
            assert best==p*(v-1)
            if b==k:
                assert good==[int(poly.nth(j)) for j in range(v**b+1)]
            cdf = occupancy(v,k,b,5)
            for n in range(6):
                brute = sum(all(sum(x[:-1]==q for x in set(seq))>=v-1
                                for q in words(v,b-1))
                            for seq in it.product(words(v,b),repeat=n))
                assert abs(cdf[n]-(brute/v**(b*n))**(k//b))<1e-13
        reports.append(dict(V=v,k=k,maps=len(codes),products=sum(is_product),
                            min_positive=min(filter(bool,penalties)),subsets=2**len(xs)))
    # Flat dictionary: exhaustive residual permutation counts.
    for n in range(7):
        rem = [p for p in it.permutations(range(6)) if p[:n]==tuple(range(n))]
        assert len(rem)==factorial(6-n)
        if n<6:
            assert sum(p[n]==n for p in rem)*(6-n)==len(rem)
    # All one-bit database encoders. Majority gives a best decoder for each index.
    db = np.array(words(2,4))
    best = 0
    for mask in range(1<<16):
        one = np.flatnonzero((mask>>np.arange(16))&1)
        counts = db[one].sum(0)
        hits = np.maximum(counts,len(one)-counts)+np.maximum(8-counts,8-len(one)+counts)
        best = max(best,int(hits.sum()))
    assert best==44
    # Calibrate all private binary conventions using equality bits alone.
    trials = 0
    for flips in words(2,4):
        observed = [a^f for a,f in zip((0,0,0,0),flips)]
        # Guess action zero on each observed token. Simulate the environment.
        feedback = [(m^f)==0 for m,f in zip(observed,flips)]
        inverse = [{m:int(not ok),1-m:int(ok)} for m,ok in zip(observed,feedback)]
        for x in words(2,8):
            for j,query in enumerate(words(2,3)):
                wire = [a^c for a,c in zip(query,flips)]
                addr = sum(inverse[i][a]<<(2-i) for i,a in enumerate(wire))
                assert inverse[3][x[addr]^flips[3]]==x[j]
                trials += 1
    # Global reward only: all slot targets for three ternary coordinates.
    scalar = []
    candidates = words(3,3)
    for target in it.product(it.permutations(range(3)),repeat=3):
        def reward(query, action):
            return all(row[t]==a for row,t,a in zip(target,query,action))
        guesses = 0
        anchor = candidates[-1]
        for guess in candidates[:-1]:
            guesses += 1
            if reward((0,0,0),guess):
                anchor = guess
                break
        for i,a in enumerate(anchor):
            rest = [other for other in range(3) if other!=a]
            probe = list(anchor)
            probe[i] = rest[0]
            guesses += 1
            if not reward(tuple(int(i==j) for j in range(3)),probe):
                rest.reverse()
            assert (a,*rest)==target[i]
        scalar.append(guesses)
    assert max(scalar)==29 and len(scalar)==216
    return dict(trees=reports, flat_size=6, index_one_bit_success=best/64,
                encoders=65536, relay_cases=trials,
                joint_only=dict(targets=len(scalar),max_episodes=max(scalar)))


class Speaker:
    """Allocate an unused token on the first encounter with a local value."""
    def __init__(self, rng):
        self.tables, self.rng = {}, rng

    def send(self, ctx, value):
        row = self.tables.setdefault(ctx,{})
        if value not in row:
            possible = [a for a in range(V) if a not in row.values()]
            row[value] = int(self.rng.choice(possible))
        return row[value]


class Listener:
    def __init__(self,rng):
        self.rows, self.rng = {}, rng

    def match(self,key,symbol,feedback):
        row = self.rows.setdefault(key,{})
        if symbol in row:
            return 0
        left = [a for a in range(V) if a not in row.values()]
        self.rng.shuffle(left)
        for i,action in enumerate(left[:-1],1):
            if feedback(action):
                row[symbol] = action
                return i
        row[symbol] = left[-1]
        return len(left)-1

    def snapshot(self,rng):
        dec = {}
        for i in range(K):
            # Missing rows are completed on demand by the evaluation pass.
            for key,row in self.rows.items():
                if key[0]!=i:
                    continue
                rest = [a for a in range(V) if a not in row.values()]
                rng.shuffle(rest)
                dec[key] = [row[a] if a in row else rest.pop() for a in range(V)]
        return dec


def transmit(team,x,b,shear):
    wire, path = [], []
    for i,s in enumerate(x):
        ctx = tuple(wire[i-i%b:i])
        m = team[i].send(ctx,s)
        path.append(((i,ctx),m))
        wire.append((m+wire[-1])%V if shear and i else m)
    return wire,path


def receive(wire,b,shear):
    return [((i,tuple(wire[i-i%b:i])),
             (m-wire[i-1])%V if shear and i else m) for i,m in enumerate(wire)]


def rank_scores(d):
    counts = np.bincount(d)
    r = (np.cumsum(counts)-0.5*counts)[d]-len(d)/2
    return r/np.linalg.norm(r)


def experiment():
    xs = words(V,K)
    array = np.array(xs)
    u,v = np.triu_indices(SIZE,1)
    distances = (array[u]!=array[v]).sum(1)
    ranks = rank_scores(distances)
    out = {}
    for model,(label,b) in enumerate(MODES.items()):
        shear = label=="Shear"
        runs = []
        for run in range(REPS):
            stream = np.random.default_rng([SEED,run,0]).integers(SIZE,size=max(TIMES))
            # The task's action conventions are unknown to all agents.
            truth = np.array([np.random.default_rng([SEED,run,1,i]).permutation(V)
                              for i in range(K)])
            targets = truth[np.arange(K),array]
            family = 0 if shear else model
            team = [Speaker(np.random.default_rng([SEED,run,2,family,i])) for i in range(K)]
            listener = Listener(np.random.default_rng([SEED,run,3,family]))
            seen = np.zeros(SIZE,bool)
            probes, draws = 0, []
            for n,j in enumerate(stream,1):
                seen[j] = True
                wire,path = transmit(team,xs[j],b,shear)
                assert receive(wire,b,shear)==path
                probes += max([1]+[listener.match(key,m,lambda a: a==targets[j,i])
                                   for i,(key,m) in enumerate(receive(wire,b,shear))])
                if n not in TIMES:
                    continue
                draws.append((listener.snapshot(np.random.default_rng([SEED,run,4,family,n])),
                              {key:set(row) for key,row in listener.rows.items()},seen.copy(),probes))
            # Deferred evaluation never feeds an unseen value into a training update.
            wires = np.array([transmit(team,x,b,shear)[0] for x in xs])
            assert len(np.unique(wires,axis=0))==SIZE
            top = float(ranks@rank_scores((wires[u]!=wires[v]).sum(1)))
            if label=="Slots":
                assert abs(top-1)<1e-12
            paths = [receive(w,b,shear) for w in wires.tolist()]
            keys = sorted({key for p in paths for key,m in p})
            indices = {key:i for i,key in enumerate(keys)}
            ix = np.array([[indices[key] for key,m in p] for p in paths])
            sy = np.array([[m for key,m in p] for p in paths])
            metrics = []
            for n,(dec,known,used,cost) in zip(TIMES,draws):
                rng = np.random.default_rng([SEED,run,5,family,n])
                pred = np.array([dec[key] if key in dec else rng.permutation(V) for key in keys])
                w = np.array([[1 if m in known.get(key,()) else 1/max(1,V-len(known.get(key,())))
                               for m in range(V)] for key in keys])
                correct = (pred[ix,sy]==targets).all(1)
                assert correct[used].all() and (~used).any()
                certain = bool((w==1).all())
                assert not certain or correct.all()
                metrics.append([used.sum(),cost,correct[~used].mean(),
                                w[ix,sy].prod(1)[~used].mean(),int(certain),int(correct.all()),top])
            runs.append(metrics)
        matrix = np.array(runs)
        names = ["distinct","episodes","accuracy","bayes","identified","perfect","spearman"]
        cdf = occupancy(V,K,b,1400)
        groups = (K//b)*V**(b-1)
        for n,prob in enumerate(cdf[1:],1):
            mu = groups*comb(V,2)*(1-2/V**b)**n
            lower = mu/(mu+1+2*(2*mu/groups)**.5)
            assert lower-1e-12 <= 1-prob <= mu+1e-12
        rows = []
        for n,values in zip(TIMES,matrix.transpose(1,0,2)):
            row = dict(n=n,exact_cdf=cdf[n])
            for name,col in zip(names,values.T):
                row[name] = float(col.mean())
                row[name+"_se"] = float(col.std(ddof=1)/np.sqrt(REPS))
            row["gap_se"] = float((values[:,2]-values[:,3]).std(ddof=1)/np.sqrt(REPS))
            assert abs(row["accuracy"]-row["bayes"])<5*row["gap_se"]+1e-10, row
            assert abs(row["identified"]-cdf[n])<0.11
            rows.append(row)
        out[label] = dict(block=b, median_certificate=next(n for n,p in enumerate(cdf) if p>=.5),
                          p95_certificate=next(n for n,p in enumerate(cdf) if p>=.95),rows=rows)
        print(label,out[label]["median_certificate"],out[label]["p95_certificate"],flush=True)
    for a,b in zip(out["Slots"]["rows"],out["Shear"]["rows"]):
        assert all(a[key]==b[key] for key in a if not key.startswith("spearman"))
    return out


def draw(r,relay):
    mpl.rcParams.update({"font.size":9, "font.family":"DejaVu Sans", "pdf.fonttype":42,
                         "axes.spines.right":False,"axes.spines.top":False,
                         "axes.edgecolor":"#96a2a9","axes.labelcolor":"#193248",
                         "text.color":"#193248","xtick.color":"#344e61","ytick.color":"#344e61"})
    def save(fig,name,title):
        fig.savefig(FIG/(name+".pdf"),metadata={"Author":AUTHOR,"Title":title,
                                               "CreationDate":None,"ModDate":None})
        plt.close(fig)
    colors = ["#00796b","#3262a8","#ba4b24","#804098"]
    fig,axes = plt.subplots(1,2,figsize=(7.0,2.95))
    fig.subplots_adjust(left=.07,right=.985,top=.86,bottom=.31,wspace=.24)
    for i,(name,d) in enumerate(r.items()):
        if name=="Shear":
            continue  # Exactly the same predictions as slots.
        rows = d["rows"]
        cdf = occupancy(V,K,d["block"],1400)
        t = np.arange(1,1401)
        axes[0].plot(t,cdf[1:],color=colors[i],lw=1.7,label=name)
        axes[0].scatter(TIMES,[x["identified"] for x in rows],color=colors[i],s=10,
                        marker="os^"[i],zorder=4)
        axes[1].plot(TIMES,[x["bayes"] for x in rows],color=colors[i],lw=1.6)
        axes[1].errorbar(TIMES,[x["accuracy"] for x in rows],
                         yerr=[2*x["accuracy_se"] for x in rows],color=colors[i],
                         fmt="os^"[i],markersize=3.2,elinewidth=.9)
    for i,ax in enumerate(axes):
        ax.set_xscale("log",base=2)
        ticks = [1,4,16,64,256,1024] if i==0 else [1,4,16,64,256,768]
        ax.set_xticks(ticks,labels=ticks)
        ax.set_ylim(-.04,1.055)
        ax.set_xlabel("Independent training draws")
        ax.grid(axis="y",color="#dee6eb",lw=.65)
        ax.set_title(["A    Complete identification","B    Held-out accuracy"][i],loc="left",
                     fontsize=10,weight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False)
    save(fig,"learning","Identification and exact-match generalization")
    fig,(ax,plot) = plt.subplots(1,2,figsize=(7,2.34),gridspec_kw={"width_ratios":[1.06,1]})
    fig.subplots_adjust(left=.01,right=.975,top=.85,bottom=.22,wspace=.36)
    ax.axis("off")
    ax.set_xlim(0,1)
    ax.set_ylim(0,1)
    ax.set_title("A    Address then answer",loc="left",weight="bold",fontsize=10)
    for i in range(3):
        x = .13+.36*i
        ax.text(x,.83,["bit 1","bit 2","bit 3"][i],ha="center",va="center",
                bbox=dict(facecolor="#dcf1ee",edgecolor="none",pad=4))
        ax.annotate("",xy=(.5+.18*(i-1),.53),xytext=(x,.73),
                    arrowprops=dict(arrowstyle="->",color=colors[0]))
    ax.text(.5,.43,"Database reads 101",ha="center",va="center",
            bbox=dict(facecolor="#e5ecf6",edgecolor="none",pad=5))
    ax.annotate("",xy=(.5,.12),xytext=(.5,.33),arrowprops=dict(arrowstyle="->",color=colors[1]))
    ax.text(.5,.035,"Listener returns entry 5",ha="center",va="center")
    plot.set_title("B    Zero-error bit budgets",loc="left",weight="bold",fontsize=10)
    for name,color,key in [("Simultaneous lower bound",colors[2],"minimum_db_bits"),
                           ("Interactive protocol",colors[0],"sent")]:
        plot.plot([x["T"] for x in relay],[x[key] for x in relay],color=color,lw=1.8,label=name)
    plot.set_yscale("log",base=2)
    plot.set_yticks([2,16,128,1024,8192],labels=["2","16","128","1,024","8,192"])
    plot.set_xticks([2,5,8,11,14])
    plot.set_xlabel("Scheduled rounds T")
    plot.grid(axis="y",color="#dee6eb",lw=.65)
    plot.legend(frameon=True,edgecolor="none",fontsize=7,loc="upper left",bbox_to_anchor=(.015,1.02))
    save(fig,"relay","Distributed indexing at one bit per turn")


def manifest():
    paths = [ROOT / name for name in (".gitignore", "README.md", "requirements.txt",
             "scripts/verify_and_run.py", "paper/main.tex", "paper/main.pdf",
             "figures/learning.pdf", "figures/relay.pdf", "data/results.json")]
    (ROOT/"SHA256SUMS.txt").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}\n"
        for p in sorted(paths)))


def main():
    import argparse
    import subprocess
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--build",action="store_true",help="compile paper before hashing")
    args.add_argument("--hash-only",action="store_true")
    opt = args.parse_args()
    if not opt.hash_only:
        DATA.mkdir(exist_ok=True)
        FIG.mkdir(exist_ok=True)
        relay = [dict(T=t,sent=t,minimum_db_bits=2**(t-1),
                      error_quarter_bound=(1+.25*log2(.25)+.75*log2(.75))*2**(t-1))
                 for t in range(2,15)]
        checks = exact_checks()
        results = experiment()
        draw(results,relay)
        package = dict(V=V,k=K,replicates=REPS,seed=SEED,checks=checks,relay=relay,models=results)
        (DATA/"results.json").write_text(json.dumps(package,indent=2,sort_keys=True,
                                                   allow_nan=False)+"\n")
    if opt.build:
        # The paper uses only bundled TeX fonts. Ignore host font aliases.
        fc = ROOT / ".local" / "texfonts"
        (fc / "etc/fonts").mkdir(exist_ok=True, parents=True)
        (fc / "etc/fonts/fonts.conf").write_text(
            "<fontconfig><cachedir>/cache</cachedir></fontconfig>\n")
        subprocess.run([os.environ.get("TECTONIC","tectonic"),"-C","-Z","deterministic-mode",
                        "--keep-logs","paper/main.tex"],cwd=ROOT,check=True,
                       env=dict(os.environ,FONTCONFIG_SYSROOT=str(fc)))
        log = (ROOT/"paper/main.log").read_text()
        assert not any(x in log for x in ("Warning:", "Overfull", "Underfull", "undefined"))
        for path in [ROOT/"paper/main.pdf", FIG/"relay.pdf", FIG/"learning.pdf"]:
            info = subprocess.check_output(["pdfinfo",path],text=True)
            fields = dict(line.split(":",1) for line in info.splitlines() if ":" in line)
            assert fields["Author"].strip()==AUTHOR and fields["Title"].strip()
            content = subprocess.check_output(["pdftotext",path,"-"],text=True)
            assert "??" not in content
            if path.name=="main.pdf":
                assert 12<=int(fields["Pages"])<=15
                assert all(x in content.split("\f")[0] for x in
                           ("Ronak Patel","Avon Labs","ronak@avonlabs.com"))
    manifest()


if __name__=="__main__":
    main()
