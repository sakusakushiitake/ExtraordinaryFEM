"""Experimental matrix-free global Newton corrector for isothermal pure Ar.

All active degrees of freedom of the pure gas are included. The operator
is one unrelaxed, nonlinearly preconditioned transport sweep minus its input.
Only the standard discharge solver may publish a result.
"""
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres


class _Captured(Exception):
    pass


class _Limit(Exception):
    pass


class _TrialFailure(Exception):
    pass


class ArgonCorrector:
    keys = ("Ar_plus", "electron", "Te", "Ar_meta", "Ar_res4", "Ar_res2")
    scales = np.array([1.e17, 1.e17, 3., 1.e17, 1.e16, 1.e16])[:, None]

    def __init__(self, kernel, parameters, media, rates):
        self.kernel = kernel
        self.parameters = parameters
        self.media = media
        self.rates = rates
        self.n = len(kernel.gas_nodes)
        self.calls = 0
        self.trace = []
        self.budget = None
        self.accept = None

    def _start(self, steps, initial, progress):
        if steps < 40 or steps % 10 or steps >= self.parameters["max_iterations"]:
            raise ValueError("Use an available checkpoint at or after step 40")
        state = {}
        def capture(i, metrics, snapshot):
            if progress is not None:
                progress(i, metrics, snapshot)
            if i == steps and snapshot is not None and "electron" in snapshot:
                state.update(snapshot)
                raise _Captured
        try:
            raw=self.kernel.discharge(self.parameters, self.media, self.rates, initial, capture)
        except _Captured:
            return state, None
        return None, raw

    def startup(self, steps=40):
        """Expose the same cold-start checkpoint for the validation comparison."""
        seed, _ = self._start(steps, {}, None)
        if seed is None:
            raise ValueError("No space-charge checkpoint before termination")
        return seed

    def pack(self, state):
        # The potential has one arbitrary additive constant. Remove its
        # first degree of freedom from both increments and residuals.
        phi = state["phi_bulk"]
        y = np.array([state[k] for k in self.keys])
        if y.shape != (len(self.keys), self.n) or not np.all(y > 0.) or not np.all(np.isfinite(y)):
            raise ValueError("Non-positive or non-finite Ar state")
        return np.r_[np.log(y/self.scales).ravel(), (phi[1:]-phi[0])/3.]

    def unpack(self, x):
        with np.errstate(over="raise", invalid="raise"):
            y = self.scales*np.exp(x[:len(self.keys)*self.n].reshape(len(self.keys), -1))
        if not np.all(np.isfinite(x)) or np.any(y<=0.) or y[2].min()<.06 or y[2].max()>24.:
            raise ValueError("Outside the admissible electron and population range")
        state = dict(zip(self.keys, y))
        state["phi_bulk"] = np.r_[0., 3.*x[len(self.keys)*self.n:]]
        return state

    def evaluate(self, x):
        if self.budget is not None and self.calls >= self.budget:
            raise _Limit
        self.calls += 1
        # The linearization must be repeatable even for close trial states.
        # The charge solve otherwise permits a relative error of .01*tolerance.
        options = dict(self.parameters, charge_iterations=10, tolerance=1.e-8, charge_reuse=0.)
        try:
            image, stats = self.kernel._argon_iteration(options, self.media, self.rates, self.unpack(x))
            f = self.pack(image)-x
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            raise _TrialFailure(str(exc)) from exc
        if not .15 < stats["density_ratio"] < 5.:
            raise _TrialFailure("Outside the unscaled density trust region")
        if not np.all(np.isfinite(f)):
            raise _TrialFailure("Non-finite Ar map")
        return f, stats

    def newton(self, state, *, tolerance=1.e-6, steps=20, width=20, interval=1.e-5):
        if not (0. < tolerance < 1. and 0. < interval < 1. and steps > 0 and width > 0):
            raise ValueError("Invalid Newton controls")
        x = self.pack(state)
        self.calls = 0
        self.trace = []
        start = perf_counter()
        f, stats = self.evaluate(x)
        for it in range(steps+1):
            scale = np.linalg.norm(f)
            err = scale/np.sqrt(len(f))
            row = dict(iteration=it, rms=float(err), residual=stats["residual"], ne_avg=stats["ne_avg"],
                       charge=stats["charge_newton_error"], evaluations=self.calls,
                       elapsed_s=perf_counter()-start)
            self.trace.append(row)
            self.last_accepted = self.unpack(x)
            if it and self.accept is not None:
                self.accept(it, stats, self.last_accepted)
            if err <= tolerance and stats["residual"] <= tolerance:
                return self.unpack(x), "converged"
            if it == steps:
                return self.unpack(x), "limit"

            def jacobian(v):
                n = np.linalg.norm(v)
                if n == 0.:return np.zeros_like(v)
                h = interval/np.max(np.abs(v))
                return (self.evaluate(x+h*v)[0]-f)/h

            matrix = LinearOperator((len(x),)*2, matvec=jacobian, dtype=float)
            history = []
            delta, flag = gmres(matrix, -f, rtol=np.clip(.25*err, .002, .15), atol=0.,
                                restart=width, maxiter=1, callback_type="pr_norm", callback=history.append)
            row.update(krylov=len(history), linear_flag=int(flag), linear_relative=float(history[-1]))
            step = min(1., 1.5/max(1., np.max(np.abs(delta))))
            for _ in range(12):
                trial = x+step*delta
                try:
                    g, next_stats = self.evaluate(trial)
                except _TrialFailure:
                    pass
                else:
                    if np.linalg.norm(g) < scale*(1.-1.e-4*step):
                        x, f, stats = trial, g, next_stats
                        row["step"] = float(step)
                        break
                step *= .5
            else:
                return self.unpack(x), "line_search"
        raise AssertionError("Unreachable")


def discharge(kernel, parameters, media, rates, initial, notify):
    """Use one iteration budget including perturbations and trial steps.

    Report the accepted-step history separately from the number of map
    evaluations. Failed trial states are never used for a checkpoint.
    """
    limit = int(parameters["max_iterations"])
    task = ArgonCorrector(kernel, parameters, media, rates)
    prefix = []
    def report(i, values, state):
        prefix.append(values.copy())
        if notify is not None:
            notify(i, values, state)

    warm = all(k in initial for k in (*task.keys, "phi_bulk"))
    if warm:
        # A new feed or a default-zero excited species needs a real
        # discharge startup before it can be represented in log space.
        warm = all(np.all(np.asarray(initial[k]) > 0.) for k in task.keys)
        warm = warm and not any(np.any(v) for k, v in initial.items() if k.startswith("N"))
    if warm:
        state = initial
    else:
        state, raw = task._start(40, initial, report)
        if raw is not None:
            return raw, dict(reason="starter_terminated", map_calls=0, trace=[],
                             startup_iterations=len(prefix), total_evaluations=len(prefix))
    starter = len(prefix)
    task.last_accepted = state
    task.budget = limit-starter-1
    task.accept = lambda i, v, x: report(starter+i, v, x if i%10==0 else None)
    details = dict(startup_iterations=starter)
    try:
        state, reason = task.newton(state, tolerance=min(1.e-6, .1*parameters["tolerance"]))
    except _Limit:
        state, reason = task.last_accepted, "budget"
    except _TrialFailure as exc:
        state, reason = task.last_accepted, "trial_failed"
        details["error"] = str(exc)
    remaining = limit-starter-task.calls
    def finalize(i, values, snapshot):
        notify(len(prefix)+i, values, snapshot)

    # Even a successful Newton step must pass the existing physical checks.
    # On failure continue from the last accepted iterate with the remaining
    # budget and the requested conventional mixing settings.
    raw = kernel.discharge(dict(parameters,max_iterations=remaining),media,rates,state,
                           finalize if notify is not None else None)
    stats = raw["stats"]
    final = int(stats["iterations"])
    details.update(reason=reason, map_calls=task.calls, trace=task.trace,
                   final_iterations=final, total_evaluations=starter+task.calls+final)
    for key, values in raw["series"].items():
        if key.startswith("history_") and len(values)==final:
            raw["series"][key]=np.r_[[s.get(key[8:],0.) for s in prefix], values]
    stats.update(iterations=final+len(prefix),argon_newton_steps=len(prefix)-starter,
                 argon_map_calls=task.calls,argon_evaluations=details["total_evaluations"])
    if reason!="converged":
        raw["warnings"].append("ar_newton_fallback")
    return raw, details
