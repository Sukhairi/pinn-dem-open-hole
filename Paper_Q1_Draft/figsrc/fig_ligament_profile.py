"""Main-text figure: sigma_yy/sigma0 along the ligament y=0 (x/R from 1 to 6), circle L/R=6.
FEM P2 reference vs PINN, VPINN, DEM at the stage-1 anchor 5x64, seed 1 each (tanh, Adam+L-BFGS;
PINN 1500 interior points, VPINN and DEM 1458). Panel (b): |error| against FEM on the same nodes.
Seed 1 is used because seed 0 of the stage-1 DEM anchor has no stored field.
Fields are read from the stored node predictions (pred columns: ux, uy, sxx, syy, sxy)."""
import os, json, numpy as np
from style import *
ROOT=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..'))
P=lambda *a: os.path.join(ROOT,*a)
r=np.load(P('results','reference_plate_hole_P2.npz')); xy=r['nodes']; s0=float(r['sigma0']); R=float(r['R'])
on=np.abs(xy[:,1])<1e-9; idx=np.where(on)[0]; idx=idx[np.argsort(xy[idx,0])]
x=xy[idx,0]/R; fem=r['syy_fem'][idx]/s0
M={'PINN':(P('results','fields','s1_L5_W64_seed1.npz'),C_PINN,'-'),'VPINN':(P('VPINN','results_V_matched','fields','s1_L5_W64_seed1.npz'),C_VPINN,'-'),'DEM':(P('DEM','results_A_matched','fields','s1_L5_W64_seed1.npz'),C_DEMF,'-')}
KREF=3.2453; out={}
fig,(a,b)=plt.subplots(1,2,figsize=(W2,2.7),constrained_layout=True)
a.plot(x,fem,color=C_FEM,lw=1.6,label=f'FEM P2 ($K_t$={fem[0]:.4f})',zorder=5)
ins=a.inset_axes([0.45,0.50,0.52,0.42])
ins.plot(x,fem,color=C_FEM,lw=1.6,zorder=5)
for m,(f,c,ls) in M.items():
    s=np.load(f)['pred'][idx,3]/s0; kt=s[0]; dk=100*abs(kt-KREF)/KREF
    err=np.abs(s-fem)
    e_all=np.load(f)['pred']
    out[m]=dict(Kt=float(kt),dK_pct=float(dk),max_abs_err_ligament=float(err.max()),
                rms_err_ligament=float(np.sqrt(np.mean(err**2))),
                e_ux_pct=float(100*np.linalg.norm(e_all[:,0]-r['ux_fem'])/np.linalg.norm(r['ux_fem'])),
                e_syy_pct=float(100*np.linalg.norm(e_all[:,3]-r['syy_fem'])/np.linalg.norm(r['syy_fem'])))
    a.plot(x,s,color=c,ls='--',lw=1.0,label=f'{m} ($K_t$={kt:.4f})')
    ins.plot(x,s,color=c,ls='--',lw=1.0,marker='o',ms=2.6,mew=0)
    b.semilogy(x,np.maximum(err,1e-6),color=c,lw=1.0,label=m)
ins.set_xlim(0.998,1.025); ins.set_ylim(3.08,3.255)
ins.axvline(1.0,color='0.6',lw=0.5,ls=':'); ins.tick_params(labelsize=6.5)
ins.set_title('near $x/R=1$ (where $K_t$ is read)',fontsize=6.8,pad=2)
a.indicate_inset_zoom(ins,edgecolor='0.5',lw=0.5)
a.set_xlim(1,6); a.set_ylim(0.9,3.4); a.set_xlabel('$x/R$ on the ligament $y=0$'); a.set_ylabel(r'$\sigma_{yy}/\sigma_0$')
a.legend(loc='lower left',bbox_to_anchor=(0.30,0.09),fontsize=6.3,handlelength=1.8)
b.set_xlim(1,6); b.set_xlabel('$x/R$ on the ligament $y=0$'); b.set_ylabel(r'$|\sigma_{yy}^{\mathrm{net}}-\sigma_{yy}^{\mathrm{FEM}}|/\sigma_0$')
b.set_ylim(1e-6,1e-1); b.legend(loc='upper right',fontsize=6.5)
panel_label(a,'(a)'); panel_label(b,'(b)')
fig.savefig('Figure_16.pdf'); fig.savefig('Figure_16.png',dpi=200)
json.dump(out,open('profile_numbers.json','w'),indent=1); print(json.dumps(out,indent=1))
