% Check of 2026-12-30: order and norm of iserstep 'LG4A', 'LG4' and 'RKMK4' in Spinach 2.13 on a
% spin-1 Hermitian generator with curved time dependence, L(t) = Sz + sin(3t) Sx + t cos(5t) Sy,
% d psi/dt = -1i L(t) psi, psi(0) = [1 0 0]', T = 2. Reference: ode45 at tight tolerances.
sys.magnet=0; sys.isotopes={'1H'}; sys.output='hush';
inter.zeeman.scalar={0};
bas.formalism='sphten-liouv'; bas.approximation='none';
spin_system=create(sys,inter); spin_system=basis(spin_system,bas);
Sx=[0 1 0; 1 0 1; 0 1 0]/sqrt(2); Sy=[0 -1i 0; 1i 0 -1i; 0 1i 0]/sqrt(2); Sz=diag([1 0 -1]);
L=@(t,psi)(Sz+sin(3*t)*Sx+t*cos(5*t)*Sy);
psi0=[1;0;0]; T=2;
[~,y]=ode45(@(t,psi)(-1i*L(t,psi)*psi),[0 T/2 T],psi0,odeset('RelTol',1e-13,'AbsTol',1e-15));
ref=y(end,:).';
grids=[25 50 100 200 400 800 1600]; methods={'LG4A','LG4','RKMK4'};
for m=1:numel(methods)
    fprintf('%s\n  steps      error   order   | |psi| - 1\n',methods{m}); prev=NaN;
    for n=grids
        dt=T/n; psi=psi0;
        for k=1:n, psi=iserstep(spin_system,{L,(k-1)*dt,methods{m}},psi,dt); end
        err=norm(psi-ref);
        fprintf('  %5d  %.3e  %5.2f   %.1e\n',n,err,log2(prev/err),abs(norm(psi)-1)); prev=err;
    end
end
