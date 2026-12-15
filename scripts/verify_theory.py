"""Check the mathematical results and render a labeled synthetic illustration.

No molecular prediction, fitted model, or selected hyperparameter is changed.
Requires NumPy; Matplotlib is needed unless --no-plot is passed.
"""

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def psd_root(matrix, inverse=False):
    values, vectors = np.linalg.eigh(matrix)
    assert values.min() > 0
    powers = 1 / np.sqrt(values) if inverse else np.sqrt(values)
    return (vectors * powers) @ vectors.T


def risk_formula(H, J, Q, mismatch, alpha, sigma2):
    h_inv = psd_root(H, inverse=True)
    V = J @ h_inv
    K = V.T @ V
    M = h_inv @ Q @ h_inv
    S = np.linalg.solve(np.eye(H.shape[0]) + alpha * K, np.eye(H.shape[0]))
    bias_vector = alpha * S @ V.T @ mismatch
    variance = sigma2 * np.trace(M @ S @ S)
    bias = bias_vector @ M @ bias_vector
    return float(variance + bias), float(variance), float(bias)


def risk_quadrature(H, J, Q, mismatch, alpha, sigma2):
    """Solve unwhitened normal equations for an exact second-moment quadrature."""
    p = H.shape[0]
    root = psd_root(H)
    noise = np.sqrt(p * sigma2) * np.concatenate([np.eye(p), -np.eye(p)]) @ root.T
    matrix = H + alpha * J.T @ J
    errors = np.linalg.solve(matrix, (noise + alpha * J.T @ mismatch).T).T
    return float(np.einsum("bi,ij,bj->b", errors, Q, errors).mean())


def matrix_checks():
    rng = np.random.default_rng(20261118)
    max_risk_error, max_derivative_error, max_null_error = 0., 0., 0.
    cases = 0
    for p in [2, 4, 7]:
        r = p + 5
        raw = rng.normal(size=(p, p))
        H = raw.T @ raw + .7 * np.eye(p)
        raw = rng.normal(size=(p + 1, p))
        Q = raw.T @ raw
        J = rng.normal(size=(r, p)) / np.sqrt(r)
        delta = rng.normal(size=r)
        sigma2 = .17
        h_inv = psd_root(H, inverse=True)
        V = J @ h_inv
        M = h_inv @ Q @ h_inv
        K = V.T @ V
        for alpha in [0., 1e-3, .03, .2, 1., 7.]:
            exact, var, bias = risk_formula(H, J, Q, delta, alpha, sigma2)
            direct = risk_quadrature(H, J, Q, delta, alpha, sigma2)
            max_risk_error = max(max_risk_error, abs(exact-direct))
            assert np.isclose(exact, direct, rtol=1e-11, atol=1e-11)
            if alpha > 0:
                a = float(np.trace(M @ K))
                k = float(np.linalg.norm(K, 2))
                d = float(np.linalg.norm(M, 2) * np.linalg.norm(V.T @ delta)**2)
                if alpha * (1+alpha*k)**2 * d < 2*sigma2*a:
                    assert exact < risk_formula(H, J, Q, delta, 0., sigma2)[0]
            cases += 1
        step = 1e-6
        numerical = (risk_formula(H, J, Q, delta, step, sigma2)[0]
                     - risk_formula(H, J, Q, delta, -step, sigma2)[0])/(2*step)
        predicted = -2*sigma2*np.trace(M @ K)
        max_derivative_error = max(max_derivative_error, abs(numerical-predicted))
        assert np.isclose(numerical, predicted, rtol=2e-8, atol=2e-8)
        # J^T-null-space differences cannot alter the fitted local estimator.
        _, _, vh = np.linalg.svd(J.T, full_matrices=True)
        null = vh[-1]
        for alpha in [.01, .5, 3.]:
            e1 = np.linalg.solve(H+alpha*J.T@J, alpha*J.T@delta)
            e2 = np.linalg.solve(H+alpha*J.T@J, alpha*J.T@(delta+4*null))
            err = np.linalg.norm(e1-e2)
            max_null_error = max(max_null_error, float(err))
            assert err < 1e-11
            other = rng.normal(size=r)
            S = np.linalg.inv(np.eye(p)+alpha*K)
            W = V @ S @ M @ S @ V.T
            r1 = risk_quadrature(H,J,Q,delta,alpha,sigma2)
            r2 = risk_quadrature(H,J,Q,other,alpha,sigma2)
            contrast = alpha**2*(delta@W@delta-other@W@other)
            assert np.isclose(r1-r2, contrast, rtol=1e-10, atol=1e-10)
            dvec = delta-other
            upper = alpha**2*np.sqrt(max(dvec@W@dvec,0))*(
                np.sqrt(max(delta@W@delta,0))+np.sqrt(max(other@W@other,0)))
            assert abs(r1-r2) <= upper + 1e-10
    return dict(quadratic_system_cases=cases, max_exact_risk_error=max_risk_error,
                max_derivative_error=max_derivative_error,
                max_null_space_parameter_error=max_null_error)


def cosine_map(theta):
    n = len(theta)
    i, j = np.where(~np.eye(n, dtype=bool))
    directions = np.eye(n)[i] - np.eye(n)[j]
    angle = theta[i]-theta[j]
    scale = np.sqrt(len(i))
    r = np.cos(angle)/scale
    J = -np.sin(angle)[:, None]*directions/scale
    second = -np.cos(angle)[:, None, None] * directions[:, :, None] * directions[:, None, :] / scale
    return r, J, second


def selection_checks():
    """Check same-noise selection, rather than treating the winner as fixed.

    Second-moment quadrature checks unbiased contrasts and their variance.
    Each realized selection also satisfies the pathwise oracle comparison.
    The probabilistic theorem is proved analytically in the manuscript.
    """
    rng = np.random.default_rng(1842)
    errors = dict(pathwise_identity=0., unbiased_risk=0.,
                  unbiased_contrast=0., contrast_variance=0.)
    realized_cases = 0
    largest_regret_bound_ratio = 0.
    for p in [2, 4, 7]:
        relation_dim = p + 5
        raw = rng.normal(size=(p, p))
        H = raw.T @ raw + .6*np.eye(p)
        raw = rng.normal(size=(p+1, p))
        Q = raw.T @ raw
        J = rng.normal(size=(relation_dim, p))/np.sqrt(relation_dim)
        h_inv = psd_root(H, inverse=True)
        V = J @ h_inv
        M = h_inv @ Q @ h_inv
        sigma2 = .17
        deltas = rng.normal(size=(6, relation_dim))
        noise = np.sqrt(p*sigma2)*np.concatenate([np.eye(p), -np.eye(p)])
        for alpha in [.01, .3, 2.]:
            S = np.linalg.solve(np.eye(p)+alpha*V.T@V, np.eye(p))
            W = V @ S @ M @ S @ V.T
            expected = np.array([risk_formula(H,J,Q,d,alpha,sigma2)[0]
                                 for d in deltas])
            differences = deltas-deltas[0]
            influence = (M @ S @ V.T @ differences.T).T
            B = np.linalg.norm(influence, axis=1).max()
            correction = sigma2*np.trace(M@S@S)-alpha**2*sigma2*np.trace(W@V@V.T)
            all_scores = []
            for q in noise:
                observed = deltas-V@q
                scores = alpha**2*np.einsum('bi,ij,bj->b',observed,W,observed)
                estimates = (S @ (q[:,None]+alpha*V.T@deltas.T)).T
                losses = np.einsum('bi,ij,bj->b',estimates,M,estimates)
                discrepancy = (scores-scores[0])-(losses-losses[0])
                exact = -2*alpha*influence@q
                errors['pathwise_identity'] = max(errors['pathwise_identity'],
                                                   float(np.max(np.abs(discrepancy-exact))))
                assert np.allclose(discrepancy,exact,rtol=1e-10,atol=1e-10)
                selected = int(np.argmin(scores))
                regret = losses[selected]-losses.min()
                # Deterministic Cauchy--Schwarz counterpart of the tail bound.
                bound = 4*alpha*np.linalg.norm(q)*B
                assert regret <= bound+1e-10
                largest_regret_bound_ratio = max(largest_regret_bound_ratio,
                                                 float(regret/bound) if bound else 0.)
                all_scores.append(scores)
                realized_cases += 1
            all_scores = np.asarray(all_scores)
            corrected_means = all_scores.mean(axis=0)+correction
            contrasts = all_scores-all_scores[:,0,None]
            exact_means = expected-expected[0]
            exact_variances = 4*alpha**4*sigma2*np.sum(
                (V.T@W@differences.T)**2,axis=0)
            errors['unbiased_risk'] = max(errors['unbiased_risk'],
                                           float(np.max(np.abs(corrected_means-expected))))
            errors['unbiased_contrast'] = max(errors['unbiased_contrast'],
                float(np.max(np.abs(contrasts.mean(axis=0)-exact_means))))
            errors['contrast_variance'] = max(errors['contrast_variance'],
                float(np.max(np.abs(contrasts.var(axis=0)-exact_variances))))
            assert np.allclose(corrected_means,expected,rtol=1e-10,atol=1e-10)
            assert np.allclose(contrasts.mean(axis=0),exact_means,rtol=1e-10,atol=1e-10)
            assert np.allclose(contrasts.var(axis=0),exact_variances,rtol=1e-10,atol=1e-10)
    return dict(realized_selection_cases=realized_cases, max_absolute_errors=errors,
                largest_regret_to_deterministic_bound_ratio=largest_regret_bound_ratio,
                note='The sub-Gaussian probability bound is analytic, not inferred from simulations.')


def nonlinear_minimum(theta0, H, target, alpha):
    theta = theta0.copy()
    def objective(th):
        r, _, _ = cosine_map(th)
        d = th-theta0
        return .5*d@H@d + .5*alpha*np.linalg.norm(r-target)**2
    for _ in range(30):
        r, J, second = cosine_map(theta)
        residual = r-target
        gradient = H@(theta-theta0)+alpha*J.T@residual
        if np.linalg.norm(gradient) < 1e-13:
            return theta
        hessian = H+alpha*(J.T@J+np.einsum("i,ijk->jk", residual, second))
        step = np.linalg.solve(hessian, gradient)
        rate = 1.
        old = objective(theta)
        while objective(theta-rate*step) > old-1e-4*rate*(gradient@step):
            rate *= .5
            if rate < 1e-8:
                raise AssertionError("Newton line search failed")
        theta -= rate*step
    raise AssertionError("Nonlinear illustration did not converge")


def nonlinear_checks():
    theta0 = np.array([-1.1, -.9, .1, .3, 1.5, 1.8])
    H = np.diag(np.linspace(1., 2., len(theta0)))
    target, _, _ = cosine_map(theta0[[1,0,3,2,5,4]])
    r0, J, _ = cosine_map(theta0)
    response = np.linalg.solve(H, J.T@(target-r0))
    rows = []
    for alpha in [.02, .01, .005, .0025]:
        fitted = nonlinear_minimum(theta0,H,target,alpha)
        vlin = np.linalg.solve(H+alpha*J.T@J, alpha*J.T@(target-r0))
        d = np.linalg.norm(vlin)
        resid = r0+J@vlin-target
        mu = np.linalg.eigvalsh(H).min()-4*alpha
        assert mu > 0
        Lr = 2.  # global Jacobian-Lipschitz bound for normalized cosines
        bound = (alpha*Lr*d*np.linalg.norm(resid)
                 +alpha*Lr*d*d*(np.linalg.norm(J,2)+Lr*d)/2)/mu
        approximation_error = np.linalg.norm(fitted-theta0-vlin)
        first_order_error = np.linalg.norm(fitted-theta0-alpha*response)
        assert approximation_error <= bound + 1e-12
        rows.append(dict(alpha=alpha, local_quadratic_error=float(approximation_error),
                         proved_upper_bound=float(bound),
                         first_order_error=float(first_order_error),
                         first_order_error_over_alpha_squared=float(first_order_error/alpha**2)))
    ratios = [row['first_order_error_over_alpha_squared'] for row in rows]
    assert max(ratios)/min(ratios) < 1.2
    # Test the derivative of a smooth risk, distinct from the supervised loss.
    ell = np.linspace(-.4,.7,len(theta0))
    risk_gradient = (ell@theta0-.3)*ell
    predicted = risk_gradient@response
    a = 1e-5
    plus = nonlinear_minimum(theta0,H,target,a)
    minus = nonlinear_minimum(theta0,H,target,-a)
    numerical = (.5*(ell@plus-.3)**2-.5*(ell@minus-.3)**2)/(2*a)
    assert np.isclose(predicted,numerical,rtol=1e-6,atol=1e-8)
    # Check the relation Jacobian against central differences.
    numerical_J = np.column_stack([(cosine_map(theta0+1e-6*np.eye(len(theta0))[k])[0]
                                   -cosine_map(theta0-1e-6*np.eye(len(theta0))[k])[0])/2e-6
                                  for k in range(len(theta0))])
    assert np.max(np.abs(numerical_J-J)) < 1e-9
    return dict(local_approximation=rows, risk_derivative_predicted=float(predicted),
                risk_derivative_finite_difference=float(numerical),
                cosine_jacobian_max_error=float(np.max(np.abs(numerical_J-J))))


def alpha_dependent_ranking():
    """Theorem 1 ranks by delta^T W_alpha delta, and W_alpha moves with alpha.

    Two fixed mismatch vectors can therefore exchange order as the guidance
    weight changes.  Here H=Q=I and K=diag(1,10), so the two assignments put
    their whole mismatch in one mode each: the stiff mode is shrunk harder as
    alpha grows, and the assignment that is worse at a small weight is better
    at a large one.  The variance term is identical for both, so the flip is
    entirely in the bias.
    """
    H = Q = np.eye(2)
    J = np.diag([1., np.sqrt(10.)])
    soft, stiff = np.array([1., 0.]), np.array([0., 1.])
    sigma2 = .05
    out = {}
    for alpha in (.1, 1.):
        a, b = (risk_formula(H, J, Q, d, alpha, sigma2) for d in (soft, stiff))
        assert abs(a[1] - b[1]) < 1e-14, 'variance term differs between assignments'
        for formula, mismatch in ((a, soft), (b, stiff)):
            quadrature = risk_quadrature(H, J, Q, mismatch, alpha, sigma2)
            assert abs(formula[0] - quadrature) < 1e-12, 'risk law vs quadrature'
        out[str(alpha)] = {'soft_mode_mismatch_risk': a[0],
                           'stiff_mode_mismatch_risk': b[0],
                           'lower_risk': 'soft' if a[0] < b[0] else 'stiff'}
    assert out['0.1']['lower_risk'] == 'soft' and out['1.0']['lower_risk'] == 'stiff', \
        'the ranking did not flip'
    crossing = float(np.sqrt(.1))
    mid = [risk_formula(H, J, Q, d, crossing, sigma2)[0] for d in (soft, stiff)]
    assert abs(mid[0] - mid[1]) < 1e-12, 'the two risks do not meet at the crossing'
    return dict(curvature_eigenvalues=[1., 10.], risks_by_alpha=out,
                crossing_alpha=crossing, ranking_is_alpha_dependent=True)


def counterexamples():
    correlated = {str(a):float((2-1/(1+a))**2) for a in [.001,.1,1.,10.]}
    assert all(v > 1 for v in correlated.values())
    labels = np.array([0.,-1.,1.])
    features = [np.array([-1.,1.,1.]),np.array([-1.,1.,2.])]
    teacher = np.array([-2.,.5,1.5]); teacher=(teacher-teacher.mean())/teacher.std()
    norm_teacher=teacher/np.abs(teacher)
    risks=[]
    for f in features:
        normalized=f/np.abs(f)
        assert np.array_equal(np.outer(normalized,normalized),np.outer(norm_teacher,norm_teacher))
        context=(f-f.mean())/f.std()
        prediction=np.array([labels[context==x].mean() for x in context])
        risks.append(float(np.mean((prediction-labels)**2)))
    assert np.allclose(risks,[2/3,0])
    return dict(correlated_noise_risk_ordinary=1., correlated_noise_guided_risks=correlated,
                zero_cosine_loss_bayes_risks=risks,
                alpha_dependent_ranking=alpha_dependent_ranking())


def illustration(output_dir, plot):
    theta=np.array([-1.1,-.9,.1,.3,1.5,1.8]); n=len(theta)
    r,J,_=cosine_map(theta)
    identity=np.arange(n);nearby=np.array([1,0,3,2,5,4])
    rng=np.random.default_rng(20261118);order=rng.permutation(n)
    cycle=np.empty(n,int);cycle[order]=np.roll(order,-1)
    permutations={"Identity donors":identity,"Nearby donors":nearby,"Random-cycle donors":cycle}
    alpha=np.logspace(-3,2,200); H=Q=np.eye(n);sigma2=.02; baseline=n*sigma2
    curves={};maxerror=0.
    for name,perm in permutations.items():
        target,_,_=cosine_map(theta[perm]);delta=target-r
        assert np.isclose(target@target,r@r)
        curve=np.array([risk_formula(H,J,Q,delta,a,sigma2) for a in alpha])/baseline
        curves[name]=curve
        for idx in [0,40,80,120,160,199]:
            direct=risk_quadrature(H,J,Q,delta,alpha[idx],sigma2)/baseline
            maxerror=max(maxerror,abs(direct-curve[idx,0]))
            assert abs(direct-curve[idx,0])<1e-10
    if plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.labelsize':9,
                             'legend.fontsize':8,'pdf.fonttype':42,'ps.fonttype':42})
        fig,axes=plt.subplots(1,2,figsize=(6.75,2.7),layout='constrained')
        colors=['#086788','#2a9d8f','#d16b27']
        for (name,curve),color in zip(curves.items(),colors):
            axes[0].plot(alpha,curve[:,0],label=name,color=color,lw=1.8)
        curve=curves['Random-cycle donors']
        axes[1].plot(alpha,curve[:,0],label='Total risk',color='#d16b27',lw=1.8)
        axes[1].plot(alpha,curve[:,1],label='Variance',color='#086788',lw=1.8)
        axes[1].plot(alpha,curve[:,2],label='Squared bias',color='#7650a0',lw=1.8)
        for ax in axes:
            ax.axhline(1,color='#808080',lw=.9,ls='--')
            ax.set_xscale('log');ax.set_xlabel(r'Guidance coefficient $\alpha$')
            ax.set_ylabel('Risk / ordinary-estimator risk')
            ax.spines[['top','right']].set_visible(False)
            ax.grid(axis='y',alpha=.18);ax.set_ylim(0,2.7)
            ax.legend(loc='upper left',frameon=False)
        axes[0].set_title('(a) Fixed six-state local model',loc='left')
        axes[1].set_title('(b) Random-cycle target',loc='left')
        output_dir.mkdir(parents=True,exist_ok=True)
        fig.savefig(output_dir/'theory_risk.pdf',
                    metadata={'CreationDate': None})
        fig.savefig(output_dir/'theory_risk.png',dpi=180)
        plt.close(fig)
    return dict(kind='Illustrative local model; not molecular benchmark data',
                angles=theta.tolist(),sigma_squared=sigma2,
                nearby_permutation=nearby.tolist(),random_cycle=cycle.tolist(),
                risk_quadrature_max_error=maxerror)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-plot',action='store_true')
    parser.add_argument('--output',type=Path,default=ROOT/'work/THEORY_VERIFICATION.json')
    parser.add_argument('--figure-dir',type=Path,default=ROOT/'figures')
    args=parser.parse_args()
    result={'status':'PASS','matrix_identities':matrix_checks(),
            'selection_identities':selection_checks(),
            'nonlinear_checks':nonlinear_checks(),'counterexamples':counterexamples(),
            'illustration':illustration(args.figure_dir,not args.no_plot),
            'scope':'Numerical checks supplement the analytic proofs. They are not additional molecular experiments or validation of the local assumptions for TabPFN.'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
