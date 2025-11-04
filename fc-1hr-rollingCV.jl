### A Pluto.jl notebook ###
# v0.20.20

using Markdown
using InteractiveUtils

# ╔═╡ d03fe510-afe1-11f0-0513-2d3ea5251c0d
# ╠═╡ show_logs = false
import Pkg; Pkg.activate(".")

# ╔═╡ 7ddc03b4-cede-457f-91cf-0dd5229e474b
using Printf, LinearAlgebra, Distributions, HypothesisTests; import Random, StatsBase

# ╔═╡ 248b55e6-e615-4b82-b970-50351a18e314
using DataFramesMeta

# ╔═╡ c707d322-6016-411b-9705-b210e611e2a3
SELF_NAME = "fc-1hr-5-rollingCV"

# ╔═╡ ff1e5052-acda-49d6-b1c6-8d805ea715a8
md"""# Abstract

__Forecast__:

- 1-step-ahead.
- Linear autoregressive model.

Forecast __evaluation__:

1. Time-series CV to measure forecast loss for each model.
   - squared error,
   - negative log-PDF: $-\ln p(x_{t+1}; \hat\theta_{t+1})$ evaluated at newly observed $x_{t+1}$.
2. Given losses $l_{0,t}$ of base model (one baseline vs many alternatives), compute loss differences $d_{m,t} = l_{m,t} - l_{0,t}$ for each competing model $m$.
3. _Goal_: check if $\exists m: \mathbb E d_{m,t} <0$ (model $m$ has _lower_ expected loss than baseline).
2. Bootstrap CI to evaluate uncertainty around $\bar{d}_m$ (sample mean difference for model $m$). If bootstrap CI contains zero, no evidence that model $m$ has lower expected loss.

Alternative models with __new features__ added into location of $p(x_t|\mathcal F_{t-1}) = \mathcal N(x_t; \mu_t, \sigma_t)$:

1. Lags + weighted mean + std.
2. Lags + (weighted mixtures => mean + standard deviation $\sqrt{\mathbb V M_t + \mathbb E V_t}$ + skewness).

__Weights__: $w_t \propto 1-\omega^t$, where higher $t$ is closer to the present, so more recent observations have higher weight. Reduces to equal weights $w_t=1/T$ for $\omega=0$.
"""

# ╔═╡ e33397c8-fadc-4940-9596-60327530c0ed
import TidierFiles, OhMyThreads

# ╔═╡ fdaf9da5-a77e-4562-9aed-f42d93373a4a
import MixtureDistributions

# ╔═╡ fb69b5cd-8cd4-44e7-8564-5ae2ad6eeb32
import CairoMakie as M

# ╔═╡ b1c4b185-f97b-425d-88f0-4ddfa106ac61
const AV{T} = AbstractVector{T}; const AM{T} = AbstractMatrix{T};

# ╔═╡ 19d2f5ed-630d-4ffd-a1d2-17e33b8a49cc
TOTAL_OBS = 15_000

# ╔═╡ afbffc9c-0e11-4278-9ccd-fafa37d03b5e
savefig(fig::M.Figure, path::AbstractString) =
	for ext in [".png", ".pdf"]
		M.save(path * ext, fig)
	end;

# ╔═╡ 8abec878-e452-4fda-bc01-0a6f117c4b5f
md"### Loss functions"

# ╔═╡ 23f58bfb-6512-4f7f-b164-88c6354fbca1
loss_se(dfc::UnivariateDistribution, obs::Real) = (mean(dfc) - obs)^2;

# ╔═╡ cc73067f-193a-40fc-a9cf-5f12963a3741
loss_nlpdf(dfc::ContinuousUnivariateDistribution, obs::Real) = -logpdf(dfc, obs);

# ╔═╡ 75263fb8-cea6-4c36-bcad-67effdd660fe
md"### Weights"

# ╔═╡ cce3454e-4ac3-494d-b3fd-02785fdbd010
begin
	weights_exp2(N::Int, p::Real=0) = begin
		@assert 0 <= p <= 1
		if p == 1
			p = 1 - 1e-5
		end
		ws = 1.0 .- p .^ (1:N)
		ws ./= sum(ws)
		StatsBase.Weights(ws)
	end

	weights_exp2(xs::AV, p::Real=0) = weights_exp2(length(xs), p)
end;

# ╔═╡ ae7f9b28-f6a4-42af-a1ea-bcd09cfb1049
weights_exp2(100, 0.8) |> sum

# ╔═╡ 47e92e14-6d1a-4d94-83b1-80fe70e5b223
let ts = 1:100
	f, a = M.lines(ts, weights_exp2(ts, 0.1), label=M.L"\omega=0.10", axis=(; ylabel=M.L"\text{Weight } w_t", xlabel="Time"))
	M.lines!(a, ts, weights_exp2(ts, 0.8), label=M.L"\omega=0.80")
	M.lines!(a, ts, weights_exp2(ts, 0.99), label=M.L"\omega=0.99")
	M.axislegend(a, position=:rb)
	f
end

# ╔═╡ d2020241-f0e4-48b4-bc29-6da658ef069e
md"### Models"

# ╔═╡ bb9eebab-2e06-4606-92ef-47c9d5d05b48
begin
	lag_matrix(series::AV, nlags::Int) = @views stack((
		series[t-nlags+1:t]
		for t in nlags:length(series)
	), dims=1)

	function AR_pairs(series::AV, nlags::Int, horizon::Int=1)
		X = lag_matrix(series, nlags + horizon)
		X, y = X[:, 1:nlags], X[:, end]
	end
end;

# ╔═╡ c6512703-7c1c-477a-9287-ad0c48e5bc75
window_features(Xlags::AM{<:Real}, callables::AV) =
	mapslices(Xlags, dims=2) do win
		[feat(win) for feat in callables]
	end;

# ╔═╡ 80238e5e-23b5-4bc8-84af-2b31438ca67a
begin
	struct SpecLinearRegression{T<:Real}
		λ::T
		function SpecLinearRegression(λ::T=0.0) where T<:Real
			@assert λ >= 0
			new{T}(λ)
		end
	end
	struct LinearRegression{T<:Real} <: ContinuousUnivariateDistribution
		spec::SpecLinearRegression{T}
		b::T
		w::Vector{T}
		σ::T
	end

	function Distributions.fit(s::SpecLinearRegression, X::AM{<:Real}, y::AV{<:Real})
		XtX = X'*X
		@simd for i in 1:size(XtX, 1)
			XtX[i, i] += s.λ
		end
		
		w = XtX \ (X' * y)
		b = mean(
			yn - dot(w, xn)
			for (xn, yn) in zip(eachrow(X), y)
		)
		σ = sqrt(mean(
			(yn - b - dot(w, xn))^2
			for (xn, yn) in zip(eachrow(X), y)
		))
		LinearRegression(s, b, w, σ)
	end

	StatsBase.predict(m::LinearRegression, x::AV{<:Real}) =
		Normal(m.b + dot(m.w, x), m.σ)
end;

# ╔═╡ 3f74820c-8d8c-4ad5-8260-c8ec6154a455
begin
	struct SpecKNN
		K::Int

		function SpecKNN(K::Int)
			@assert K > 0
			new(K)
		end
	end
	
	struct KNN{T<:Real, TX<:AM{T}, Ty<:AV{T}}
		spec::SpecKNN
		X::TX # NOT a copy!
		y::Ty # NOT a copy!

		function KNN(spec::SpecKNN, X::AM{T}, y::AV{T}) where T<:Real
			new{T, typeof(X), typeof(y)}(spec, X, y)
		end
	end

	Distributions.fit(spec::SpecKNN, X::AM{<:Real}, y::AV{<:Real}) =
		KNN(spec, X, y)

	function StatsBase.predict(m::KNN, xnew::AV{<:Real})
		@assert size(m.X) == (length(m.y), length(xnew))
		distances = [
			sqrt(sum((x1 - x2)^2 for (x1, x2) in zip(row, xnew)))
			for row in eachrow(m.X)
		]
		thresh = partialsort(distances, m.spec.K)
		@. distances = distances <= thresh
		weights = StatsBase.Weights(distances)
		
		Normal(
			mean(m.y, weights), std(m.y, weights)
		)
	end
end;

# ╔═╡ 01b4658a-bb3a-43ad-8fd1-fb81ae1c5c44
let N = 20
	X, y = randn(N, 5), randn(N)
	xnew = randn(5)
	StatsBase.predict(fit(SpecKNN(5), X, y), xnew), fit(SpecKNN(10), X, y)
end

# ╔═╡ 9d96a6ab-3263-4413-872a-7109e29ca16a
m = fit(SpecLinearRegression(10.0), randn(100, 5), randn(100))

# ╔═╡ 86fef498-9d9c-49a6-b047-31f229cc00cb
StatsBase.predict(m, randn(5))

# ╔═╡ 8e092d44-1665-43ad-b7a1-8b8c7e0f6eea
md"""
```math
x_t = w_0 + \sum_{i=1}^p w_i x_{t-i} + \sum_f a_f y_f + \varepsilon_t
```

```math
\begin{aligned}
m_t &= \text{fitMixture}((x_t, x_{t-1}, \dots, x_{t-100}))\\
y_t &= [\text{mean}(m_t), \text{std}(m_t)]
\end{aligned}
```
"""

# ╔═╡ 70afb1e6-83c6-47f1-ab24-4dce0dcc691d
md"## Rolling window forward validation"

# ╔═╡ fc638418-c9dd-4a7e-91c6-f19ec28c40df
let markersize = 20
	T, trainsz, nexamples = 10, 5, 6
	xs = 1:T
	fig = M.Figure()
	ax = M.Axis(fig[1,1], xlabel="Time", ylabel="Validation split", title="Rolling window forward validation")
	for ex in 1:nexamples
		if (T - (trainsz + ex - 1) <= 0) || (T - (1 + ex-1+trainsz) <= 0)
			break
		end
		level = nexamples-ex+1
		train = [
			fill(missing, ex-1);
			fill(level, trainsz);
			fill(missing, T - (trainsz + ex - 1))
		]
		val = [
			fill(missing, ex-1+trainsz);
			level;
			fill(missing, T - (1 + ex-1+trainsz))
		]
		M.scatter!(ax, xs, train; markersize, color=:blue)
		M.scatter!(ax, xs, val; markersize, color=:red, marker=:rect)
	end
	ax.xticks = xs
	ax.yticks = 1:nexamples
	fig
end

# ╔═╡ 5adab15e-4398-47db-a913-8ee876550c4f
md"""
`cv_rolling` returns predictive distributions and corresponding observations. Each such pair can be used to compute a score/loss.
"""

# ╔═╡ 70b181cb-e80a-4b0d-9533-053811d4092a
function cv_rolling(
	model, X::AM{<:Real}, y::AV{<:Real}, trainsz::Int
)
	nwin, nfeat = size(X)
	pairs = @views [
		let
			Xtrain, ytrain = X[t-trainsz+1:t, :], y[t-trainsz+1:t]
			xval, yval = X[t+1, :], y[t+1]
			mfit = fit(model, Xtrain, ytrain)
			dfc = StatsBase.predict(mfit, xval)
			(; dfc, yval)
		end
		for t in trainsz:(nwin - 1)
	]
	dfc = [p.dfc for p in pairs]
	yval = [p.yval for p in pairs]
	(; dfc, yval)
end;

# ╔═╡ b17555e4-95d0-44aa-bf6e-4c6a67b42860
losses = let
	X, y = AR_pairs(randn(10000), 5)
	cv_rolling(SpecLinearRegression(0.0), X, y, 100)
end

# ╔═╡ aa273305-7698-4e32-bc21-61dd109f5b75
function losses2latex(
	title::AbstractString, label::AbstractString,
	γ::Real,
	losses::Pair{<:AbstractString, <:Dict{<:Tuple{<:Int, <:Real}, <:AV{<:Real}}}...; io=IOBuffer(), mul::Integer=100
)
	α = 1 - γ
	title = title * @sprintf(
		" \\texttt{avg} are point estimates, \$%.1f%%\$ and \$%.1f%%\$ are bounds of the \$%.1f%%\$ confidence intervals.",
		100α/2, 100 * (1-α/2), 100γ
	)
	println(io, "\\begin{table}\\centering")
	println(io, "\\caption{$title (Values are \$\\times $mul\$)}")
	
	repc = repeat("|ccc", length(losses))
	println(io, "\\begin{tabular}{ll$repc}")
	println(io, raw"\toprule")
	print(io, raw"\textbf{p} & \textbf{$\omega$}")
	for l in losses
		print(io, " & \\multicolumn{3}{|c}{\\textbf{$(l[1])}}")
	end
	println(io, raw"\\\\")
	print(io, " &")
	for l in losses
		@printf(io, " & %.1f\\%% & avg & %.1f\\%% ", 100α/2, 100 * (1-α/2))
	end
	println(io, raw"\\ \midrule")

	ps = [p for (p, w) in keys(first(losses)[2])] |> unique |> sort
	ws = [w for (p, w) in keys(first(losses)[2])] |> unique |> sort
	for (i, p) in enumerate(ps)
		for w in ws
			print(io, "$p & $w")
			for (name, lpw) in losses
				l = lpw[(p, w)] .* mul
				@printf(io, " & %.3f & %.3f & %.3f", l...)
			end
			println(io, raw"\\\\")
		end
		println(io, (i < length(ps)) ? raw"\midrule" : raw"\bottomrule")
	end
	
	println(io, "\\end{tabular}\\label{$label}")
	println(io, raw"\end{table}")
	String(take!(io))
end

# ╔═╡ 6cf26144-e8df-4c9b-802c-2999e1b6491e
md"# Real data"

# ╔═╡ df0db93a-1728-459a-9fcb-c4e9a9c232e1
df = TidierFiles.read_parquet("../data/omni_min_20200101-20250101_1h.parquet")

# ╔═╡ 59b7eaf9-bdcb-4a14-bc67-606ac783f48a
fig0 = let
	xs = identity.(df[1:TOTAL_OBS, :datetime])
	BX = df[1:TOTAL_OBS, :BX]
	
	f, a1 = M.lines(xs, BX, linewidth=0.5, axis=(; ylabel=M.L"\mathrm{BX}"))
	a2, = M.lines(f[2, 1], xs, [0; diff(BX)], linewidth=0.5, axis=(; ylabel=M.L"\Delta \mathrm{BX}"))
	M.hidexdecorations!(a1, grid=false)
	M.linkaxes!(a1, a2)
	f
end

# ╔═╡ 98a26820-19cb-4a9b-83d5-7ba8299e8039
savefig(fig0, "img/fig0")

# ╔═╡ dec6f614-0361-450e-8e37-5d604e7a1d5f
series_diff = skipmissing(df[!, :BX]) |> collect |> diff; length(series_diff)

# ╔═╡ 19c32333-45b3-4409-a909-d6ecfd186c52
series_diff_part = series_diff[1:TOTAL_OBS];

# ╔═╡ b30eb982-55f8-41e5-ad40-d3fb7d211f26
bootstrap_statistic(
	xs::AV{<:Real}, callable=mean;
	nrep::Integer=10_000, rng::Random.AbstractRNG=Random.default_rng()
) = [
	callable(rand(rng, xs) for _ in eachindex(xs))
	for _ in 1:nrep
];

# ╔═╡ 700310c5-8add-48c9-9b6d-dd4256eee315
bootstrap_CI(
	xs::AV{<:Real}, γ::Real, callable=mean;
	nrep::Integer=10_000, rng::Random.AbstractRNG=Random.default_rng()
) = begin
	@assert 0 < γ < 1
	α = (1 - γ) / 2
	theta_hat = callable(xs)
	lo, hi = quantile(
		bootstrap_statistic(xs, callable; nrep, rng),
		[α, 1-α]
	)
	(2theta_hat - hi, 2theta_hat - lo)
end;

# ╔═╡ de9888a9-b41c-4b3f-9e0c-dd19c5d0d649
@doc raw"""
    bootstrap_CI_ratio(xs::AV{<:Real}, ys::AV{<:Real}, γ::Real)

Bootstrap CI for $\frac{\mathbb E X}{\mathbb E Y} - 1$. Assumes that `(xs[i], ys[i])` are a _pair_ and resamples these pairs.
"""
bootstrap_CI_ratio(
	xs::AV{<:Real}, ys::AV{<:Real}, γ::Real;
	nrep::Integer=10_000, rng::Random.AbstractRNG=Random.default_rng()
) = begin
	@assert length(xs) == length(ys)
	@assert 0 < γ < 1
	α = (1 - γ) / 2
	N = length(xs)
	sample = [
		let
			idxs = rand(rng, 1:N, N)
			mean(xs[i] for i in idxs) / mean(ys[i] for i in idxs) - 1
		end
		for _ in 1:nrep
	]
	theta_hat = mean(xs) / mean(ys) - 1
	lo, hi = quantile(sample, [α, 1-α])
	(; lo=2theta_hat - hi, avg=theta_hat, hi=2theta_hat - lo)
end

# ╔═╡ 5d457048-9208-40c1-9393-17d77fac7a3a
bootstrap_CI_ratio(rand(100), rand(100), 0.95)

# ╔═╡ a1e82908-ee58-43ad-a224-77706a6019f9
let data = randn(200)
	bootstrap_CI(data, 0.95), bootstrap_CI(data, 0.95, std)
end

# ╔═╡ 628f171c-f97e-452c-b3ae-c09c7a0ffe30
let trainsz = 200
	X, y = @views AR_pairs(series_diff_part, 5)
	losses_5 = let
		spec = SpecLinearRegression(0.0)
		dfc, obs = cv_rolling(spec, X, y, trainsz)
		loss_nlpdf.(dfc, obs)
	end
	losses_5_01 = let
		spec = SpecLinearRegression(0.1)
		dfc, obs = cv_rolling(spec, X, y, trainsz)
		loss_nlpdf.(dfc, obs)
	end

	CI_boot = bootstrap_CI(losses_5_01 .- losses_5, 0.95)
	@printf("Boot 95%% CI: (%.3e, %.3e)", CI_boot[1], CI_boot[2])

	DieboldMarianoTest(losses_5_01, losses_5, loss=identity)
end

# ╔═╡ 15b1b2d7-50f6-4325-9fde-5c1a0878f864
md"Bootstrap CI is similar to Diebold-Mariano CI, OK."

# ╔═╡ e973d7f2-45fa-4190-b0e9-c6711cfefe5f
function plot_CIs(loss_CIs::Dict{<:Tuple{<:Real, <:Real}, <:AV{<:Real}}, title::AbstractString=""; relative::Bool=false)
	ps = sort(unique(p for (p, _) in keys(loss_CIs)))
	ws = sort(unique(w for (p, w) in keys(loss_CIs)))

	fig = M.Figure()
	title = relative ? "$title (relative)" : title
	ylabel = relative ? M.L"(\mathbb{E} l_ω / \mathbb{E} l - 1) \times 100%" : M.L"\mathbb{E}(l_ω - l)"
	ax = M.Axis(fig[1,1]; title, ylabel)
	for (i, w) in enumerate(ws)
		lo = [loss_CIs[(p, w)][1] for p in ps]
		avg = [loss_CIs[(p, w)][2] for p in ps]
		hi = [loss_CIs[(p, w)][3] for p in ps]

		ps_tmp = ps .+ (i-1) .* 0.15
		M.rangebars!(ax, ps_tmp, lo, hi)
		M.scatter!(ax, ps_tmp, avg, label=@sprintf("ω=%.2f", w))
	end
	M.hlines!(ax, 0.0, color=:red, linestyle=:dash)
	ax.xticks = ps
	M.axislegend(ax, position=:rb, framevisible=false)
	fig
end;

# ╔═╡ 7fef270f-5463-417a-a6b5-e85df1456106
md"## Compute features"

# ╔═╡ 044bbedc-3210-4cd5-9ea1-c5b5ebb41fcc
begin
	abstract type AbstractFeatures end
	
	struct FeatSampleMom{T<:Real} <: AbstractFeatures
		w::T
		function FeatSampleMom(w::T) where T<:Real
			@assert 0 <= w <= 1
			new{T}(w)
		end
	end
	struct FeatMixMom{T<:Real} <: AbstractFeatures
		w::T
		K::Int
	end
	
	get_features(::Nothing, X::AM{<:Real}) = nothing
	get_features(f::FeatSampleMom, X::AM{<:Real}) = begin
		_, winsz = size(X)
		weights = weights_exp2(winsz, f.w)
		wmean(xs) = mean(xs, weights)
		wstd(xs) = std(xs, weights)
		wskewness(xs) = skewness(xs, weights)
		
		mapslices(X, dims=2) do win
			[wmean(win), wstd(win), wskewness(win)]
		end
	end
	get_features(f::FeatMixMom, X::AM{<:Real}) = begin
		_, winsz = size(X)
		weights = weights_exp2(winsz, f.w)
		
		mapslices(X, dims=2) do window
			mix = fit_mle(
				MixtureDistributions.FiniteMixtureFull{f.K},
				window, weights,
				regV=MixtureDistributions.RegInverseGamma(0.01)
			)
			[mean(mix), std(mix), skewness(mix)]
		end
	end
end;

# ╔═╡ cff27290-c0b0-4018-8891-c92ed5efee68
md"""## Run forward validation for multiple AR(p) orders

- Default `winsz=200` means that the window size is $W=200$:  for each time step, take the window $(x_{t-200+1}, x_{t-200+2}, \dots, x_t)$ and fit mixture to it.
"""

# ╔═╡ a28a9954-9105-4ffb-b97c-1a1dcfb1377a
function CV_brute_AR_order(
	series::AV{<:Real},
	model, features::Union{Nothing, <:AbstractFeatures}=nothing,
	winsz::Integer=200;
	ps = 1:10,
	trainsz = 300
)
	X, y = AR_pairs(series, winsz)
	Xmore = get_features(features, X)

	proc_one(p::Real) = begin
		Xlags = @view X[:, end-p:end]
		Xfull = (Xmore === nothing) ? Xlags : hcat(Xlags, Xmore)

		p => cv_rolling(model, Xfull, y, trainsz)
	end
	proc_one.(ps) |> Dict
end;

# ╔═╡ 9be5ad3b-ae5e-428a-a257-f45ca1f71126
losses_vs_baseline(losses_competitor, losses_baseline, γ::Real=0.95; relative::Bool=false) =
	OhMyThreads.tcollect(
		let
			lo, avg, hi = if !relative
				dlosses = losses_comp .- losses_baseline[p]
				lo, hi = bootstrap_CI(dlosses, γ)
				(lo, mean(dlosses), hi)
			else
				lo, avg, hi = bootstrap_CI_ratio(losses_comp, losses_baseline[p], γ)
				(100*lo, 100*avg, 100*hi)
			end
			((p, w), [lo, avg, hi])
		end
		for ((p, w), losses_comp) in collect(losses_competitor)
	) |> Dict;

# ╔═╡ e6d50405-c539-41aa-9e56-93933356d080
md"""
```math
\hat p(x_n) = \mathcal N(x_n; \hat w + \dots, \hat\sigma)
```
"""

# ╔═╡ b3291d63-48a1-47ca-b101-a643f24374ee
forecasts_AR_LinReg = CV_brute_AR_order(
	series_diff_part, SpecLinearRegression(), trainsz=500
);

# ╔═╡ 96c4f149-8f54-4b15-af96-df037fcda0b0
@info "Statistics:" nforecasts=length(forecasts_AR_LinReg[1][1]) n_ARorders=length(forecasts_AR_LinReg)

# ╔═╡ 46f96093-2f7c-4991-8727-e3ec4ec0c99e
compute_loss(loss_fn, forecasts) = Dict(
	key => loss_fn.(dfc, obs)
	for (key, (dfc, obs)) in forecasts
);

# ╔═╡ ab97c10d-6def-4e05-81d3-8a3777387399
NLLs_AR_LinReg = compute_loss(loss_nlpdf, forecasts_AR_LinReg)

# ╔═╡ 7ca5338c-25df-4a1c-9610-cdf3baa4a0de
NLLs_AR_KNN = compute_loss(
	loss_nlpdf, CV_brute_AR_order(series_diff_part, SpecKNN(5), trainsz=500)
);

# ╔═╡ 5a59b898-83f6-414b-97c4-4f6b01fce3d3
losses_vs_baseline(
	Dict(
		(p, nothing) => l
		for (p, l) in NLLs_AR_KNN
	), NLLs_AR_LinReg
)

# ╔═╡ 1f6023d3-1b74-4af4-b230-0ae6906c0d6a
md"## AR(p) with and without features"

# ╔═╡ 5e067f5c-81ed-4cb8-b093-b3346aa07292
md"""
```math
\bar{x} = \sum_{n=1}^N 1/N x_n, \quad \sum_{n=1}^N w_n x_n
```
"""

# ╔═╡ 12264675-3f4d-4b88-a727-490650a34280
forecasts_weighted_mom = @time OhMyThreads.tmap(
	w->Dict(
		(p, w) => (; dfc, obs)
		for (p, (dfc, obs)) in CV_brute_AR_order(
			series_diff_part, SpecLinearRegression(), FeatSampleMom(w), trainsz=500
		)
	), [0.0, 0.7, 0.9, 0.99]
) |> Iterators.flatten |> Dict;

# ╔═╡ 55ce8493-3f64-4f54-8773-186b5eff6304
forecasts_weighted_mix2 = @time OhMyThreads.tmap(
	w->Dict(
		(p, w) => (; dfc, obs)
		for (p, (dfc, obs)) in CV_brute_AR_order(
			series_diff_part, SpecLinearRegression(), FeatMixMom(w, 2), trainsz=500
		)
	), [0.0, 0.7, 0.9, 0.99]
) |> Iterators.flatten |> Dict;

# ╔═╡ ee65759e-6b42-48dd-808a-198d0c1238cd
forecasts_weighted_mix4 = OhMyThreads.tmap(
	w->Dict(
		(p, w) => (; dfc, obs)
		for (p, (dfc, obs)) in CV_brute_AR_order(
			series_diff_part, SpecLinearRegression(), FeatMixMom(w, 4), trainsz=500
		)
	), [0.0, 0.7, 0.9, 0.99]
) |> Iterators.flatten |> Dict;

# ╔═╡ ed8cb5b0-5350-47e4-8f63-d8fff0c1c5dc
NLLs_weighted_mom = compute_loss(loss_nlpdf, forecasts_weighted_mom)

# ╔═╡ 9ce162c8-d19f-4f2b-8b66-dfd0fc6a1351
NLLs_weighted_mix2 = compute_loss(loss_nlpdf, forecasts_weighted_mix2)

# ╔═╡ bf65c69e-8c6e-4fd1-a1ef-839d59979fce
NLLs_weighted_mix4 = compute_loss(loss_nlpdf, forecasts_weighted_mix4);

# ╔═╡ df410b44-8f53-42f7-9c78-650b55629e83
losses_vs_baseline_pairwise(losses_competitor, losses_baseline, γ::Real=0.95) =
	OhMyThreads.tcollect(
		let
			dlosses = losses_comp .- losses_baseline[(p, w)]
			lo, hi = bootstrap_CI(dlosses, γ)
			((p, w), [lo, mean(dlosses), hi])
		end
		for ((p, w), losses_comp) in collect(losses_competitor)
	) |> Dict;

# ╔═╡ c8f82b71-eb1c-4c25-90df-8bf3bee488e9
NLLs_moments_vs_AR_rel = losses_vs_baseline(NLLs_weighted_mom, NLLs_AR_LinReg, relative=true)

# ╔═╡ 16d31c4f-07ab-4cd7-8023-94738d89b51d
NLLs_moments_vs_AR = losses_vs_baseline(NLLs_weighted_mom, NLLs_AR_LinReg);

# ╔═╡ 7f26f432-c370-4025-b549-fbfe38ed9392
NLLs_momentsMIX2_vs_AR = losses_vs_baseline(NLLs_weighted_mix2, NLLs_AR_LinReg);

# ╔═╡ f26428a8-6fae-466b-b1bc-85eac8d2f257
NLLs_momentsMIX4_vs_AR = losses_vs_baseline(NLLs_weighted_mix4, NLLs_AR_LinReg);

# ╔═╡ 01e401bf-4193-4fe6-bbdc-40d731bac48b
losses2latex(
	raw"Negative log-likelihood loss differences vs baseline AR(p) ($\times 100$). $K\in\{2,4\}$ is the number of components in each finite mixture.",
	"tbl:mix_vs_AR",
	0.95,
	"Sample moments" => Dict(
		(p, w) => l
		for ((p, w), l) in NLLs_moments_vs_AR
		if (p in [1, 10]) || (p % 2 == 0)
	),
	"mix: K=2" => Dict(
		(p, w) => l
		for ((p, w), l) in NLLs_momentsMIX2_vs_AR
		if (p in [1, 10]) || (p % 2 == 0)
	),
	"mix: K=4" => Dict(
		(p, w) => l
		for ((p, w), l) in NLLs_momentsMIX4_vs_AR
		if (p in [1, 10]) || (p % 2 == 0)
	)
) |> println

# ╔═╡ 47d5d34a-d02b-4302-b88c-cb5f15f770cc
plot_CIs(NLLs_moments_vs_AR_rel, "Weighted moments vs AR(p)", relative=true)

# ╔═╡ 77ff62b7-5357-49f9-abab-a988e02c5490
plot_CIs(NLLs_moments_vs_AR, "Weighted moments vs AR(p)", relative=false)

# ╔═╡ 0b681b0f-8850-4411-b59e-3af30a50529a
md"""Maximum **weighted** likelihood:
```math
\begin{aligned}
\hat\theta &= \arg\max_{\theta} \sum_{n=1}^N \frac1N \log p(x_n; \theta)\\
\hat\theta(\omega) &= \arg\max_{\theta} \sum_{n=1}^N w_n(\omega) \log p(x_n; \theta)
\end{aligned}
```
"""

# ╔═╡ 01830f7c-fdda-44fe-80b9-ca6b60fbba26
fig1 = plot_CIs(NLLs_momentsMIX2_vs_AR, "Weighted mix(2) vs AR(p)")

# ╔═╡ eeda03e9-af80-41ca-93e1-1eb4db66c848
savefig(fig1, "img/fig1")

# ╔═╡ 434791e8-5cfe-4c1e-9598-9cfd183ff151
md"""
Giving more weight ($w\to 1$) to more recent observations lowers loss wrt baseline.

Note that adding weighted `(mean, std)` is equivalent to estimating a normal distribution for each window via weighted ML.
"""

# ╔═╡ 86853fb1-5ae3-459d-925f-9b0eed8b1e7b
md"## Mixture moments vs sample moments (baseline)"

# ╔═╡ 2a4caefd-9ad8-4726-82d6-e4ef2430ef63
NLLs_mix2_vs_mom = losses_vs_baseline_pairwise(NLLs_weighted_mix2, NLLs_weighted_mom)

# ╔═╡ 0c4393a9-72b6-4818-be0b-4d292d8f9c9c
NLLs_mix4_vs_mom = losses_vs_baseline_pairwise(NLLs_weighted_mix4, NLLs_weighted_mom);

# ╔═╡ 58730588-24d4-4dd9-bec1-e8a708595dd8
fig2 = plot_CIs(NLLs_mix2_vs_mom, "Weighted: mix(2) vs sample moments")

# ╔═╡ 641cc4bc-3a9a-4636-b1c2-4f984f823c87
savefig(fig2, "img/fig2")

# ╔═╡ 070c46d0-6934-4e1f-a4f9-f93a41cdc7e4
plot_CIs(NLLs_mix4_vs_mom, "Weighted: mix(4) vs sample moments")

# ╔═╡ 98ac2495-26e7-4ab0-9524-052f7f27f47f
losses2latex(
	"Negative log-likelihood loss differences: weighted mixture moments vs weighted sample moments.",
	"tbl:mix_vs_sample",
	0.95,
	"mix: K=2" => Dict(
		(p, w) => l
		for ((p, w), l) in NLLs_mix2_vs_mom
		if (p in [1, 10]) || (p % 2 == 0)
	),
	"mix: K=4" => Dict(
		(p, w) => l
		for ((p, w), l) in NLLs_mix4_vs_mom
		if (p in [1, 10]) || (p % 2 == 0)
	)
) |> println

# ╔═╡ e46e90c5-7ada-4906-bdcb-b7cae4fbde6d
md"## Increase window size from $W=200$ to $W=600$"

# ╔═╡ 0c10bec7-d980-42db-957d-302ec7d6ab63
forecastss_AR_w600 = CV_brute_AR_order(series_diff_part, SpecLinearRegression(), nothing, 600, trainsz=500);

# ╔═╡ 8bf6a8bd-7a78-489b-b499-3ac900e62fe0
forecastss_weighted_mom_w600 = OhMyThreads.tmap(
	w->Dict(
		(p, w) => (; dfc, obs)
		for (p, (dfc, obs)) in CV_brute_AR_order(
			series_diff_part, SpecLinearRegression(), FeatSampleMom(w), 600, trainsz=500
		)
	), [0.0, 0.7, 0.9, 0.99]
) |> Iterators.flatten |> Dict;

# ╔═╡ 10a5b6c8-525c-4d8c-aed7-78187737dee0
forecasts_weighted_mix2_w600 = OhMyThreads.tmap(
	w->Dict(
		(p, w) => (; dfc, obs)
		for (p, (dfc, obs)) in CV_brute_AR_order(
			series_diff_part, SpecLinearRegression(), FeatMixMom(w, 2), 600, trainsz=500
		)
	), [0.0, 0.7, 0.9, 0.99]
) |> Iterators.flatten |> Dict;

# ╔═╡ 614e9d48-efd6-41fc-87cf-fc2a825cb451
NLLs_AR_w600, NLLs_weighted_mom_w600, NLLs_weighted_mix2_w600 = (
	compute_loss(loss_nlpdf, forecastss_AR_w600),
	compute_loss(loss_nlpdf, forecastss_weighted_mom_w600),
	compute_loss(loss_nlpdf, forecasts_weighted_mix2_w600)
);

# ╔═╡ e3220e05-a8d7-4f54-aa5b-9bc3cfc9c370
plot_CIs(
	losses_vs_baseline(NLLs_weighted_mix2_w600, NLLs_AR_w600),
	"Weighted: mix(2) vs AR(p), W=600"
)

# ╔═╡ 9d93ce94-557a-43d6-a4e7-e4d51bc5cc49
fig3 = plot_CIs(
	losses_vs_baseline_pairwise(NLLs_weighted_mix2_w600, NLLs_weighted_mom_w600),
	"Weighted: mix(2) vs sample moments, W=600"
)

# ╔═╡ e951398a-6b4c-425c-a8ad-6ae9403c9448
savefig(fig3, "img/fig3")

# ╔═╡ Cell order:
# ╟─c707d322-6016-411b-9705-b210e611e2a3
# ╟─ff1e5052-acda-49d6-b1c6-8d805ea715a8
# ╠═d03fe510-afe1-11f0-0513-2d3ea5251c0d
# ╠═7ddc03b4-cede-457f-91cf-0dd5229e474b
# ╠═e33397c8-fadc-4940-9596-60327530c0ed
# ╠═fdaf9da5-a77e-4562-9aed-f42d93373a4a
# ╠═248b55e6-e615-4b82-b970-50351a18e314
# ╠═fb69b5cd-8cd4-44e7-8564-5ae2ad6eeb32
# ╠═b1c4b185-f97b-425d-88f0-4ddfa106ac61
# ╠═19d2f5ed-630d-4ffd-a1d2-17e33b8a49cc
# ╠═afbffc9c-0e11-4278-9ccd-fafa37d03b5e
# ╟─8abec878-e452-4fda-bc01-0a6f117c4b5f
# ╠═23f58bfb-6512-4f7f-b164-88c6354fbca1
# ╠═cc73067f-193a-40fc-a9cf-5f12963a3741
# ╟─75263fb8-cea6-4c36-bcad-67effdd660fe
# ╠═cce3454e-4ac3-494d-b3fd-02785fdbd010
# ╠═ae7f9b28-f6a4-42af-a1ea-bcd09cfb1049
# ╠═47e92e14-6d1a-4d94-83b1-80fe70e5b223
# ╟─d2020241-f0e4-48b4-bc29-6da658ef069e
# ╠═bb9eebab-2e06-4606-92ef-47c9d5d05b48
# ╠═c6512703-7c1c-477a-9287-ad0c48e5bc75
# ╠═80238e5e-23b5-4bc8-84af-2b31438ca67a
# ╠═3f74820c-8d8c-4ad5-8260-c8ec6154a455
# ╠═01b4658a-bb3a-43ad-8fd1-fb81ae1c5c44
# ╠═9d96a6ab-3263-4413-872a-7109e29ca16a
# ╠═86fef498-9d9c-49a6-b047-31f229cc00cb
# ╟─8e092d44-1665-43ad-b7a1-8b8c7e0f6eea
# ╟─70afb1e6-83c6-47f1-ab24-4dce0dcc691d
# ╠═fc638418-c9dd-4a7e-91c6-f19ec28c40df
# ╟─5adab15e-4398-47db-a913-8ee876550c4f
# ╠═70b181cb-e80a-4b0d-9533-053811d4092a
# ╠═b17555e4-95d0-44aa-bf6e-4c6a67b42860
# ╠═aa273305-7698-4e32-bc21-61dd109f5b75
# ╟─6cf26144-e8df-4c9b-802c-2999e1b6491e
# ╠═df0db93a-1728-459a-9fcb-c4e9a9c232e1
# ╠═59b7eaf9-bdcb-4a14-bc67-606ac783f48a
# ╠═98a26820-19cb-4a9b-83d5-7ba8299e8039
# ╠═dec6f614-0361-450e-8e37-5d604e7a1d5f
# ╠═19c32333-45b3-4409-a909-d6ecfd186c52
# ╠═b30eb982-55f8-41e5-ad40-d3fb7d211f26
# ╠═700310c5-8add-48c9-9b6d-dd4256eee315
# ╠═de9888a9-b41c-4b3f-9e0c-dd19c5d0d649
# ╠═5d457048-9208-40c1-9393-17d77fac7a3a
# ╠═a1e82908-ee58-43ad-a224-77706a6019f9
# ╠═628f171c-f97e-452c-b3ae-c09c7a0ffe30
# ╟─15b1b2d7-50f6-4325-9fde-5c1a0878f864
# ╠═e973d7f2-45fa-4190-b0e9-c6711cfefe5f
# ╟─7fef270f-5463-417a-a6b5-e85df1456106
# ╠═044bbedc-3210-4cd5-9ea1-c5b5ebb41fcc
# ╟─cff27290-c0b0-4018-8891-c92ed5efee68
# ╠═a28a9954-9105-4ffb-b97c-1a1dcfb1377a
# ╠═9be5ad3b-ae5e-428a-a257-f45ca1f71126
# ╟─e6d50405-c539-41aa-9e56-93933356d080
# ╠═b3291d63-48a1-47ca-b101-a643f24374ee
# ╟─96c4f149-8f54-4b15-af96-df037fcda0b0
# ╠═46f96093-2f7c-4991-8727-e3ec4ec0c99e
# ╠═ab97c10d-6def-4e05-81d3-8a3777387399
# ╠═7ca5338c-25df-4a1c-9610-cdf3baa4a0de
# ╠═5a59b898-83f6-414b-97c4-4f6b01fce3d3
# ╟─1f6023d3-1b74-4af4-b230-0ae6906c0d6a
# ╟─5e067f5c-81ed-4cb8-b093-b3346aa07292
# ╠═12264675-3f4d-4b88-a727-490650a34280
# ╠═55ce8493-3f64-4f54-8773-186b5eff6304
# ╠═ee65759e-6b42-48dd-808a-198d0c1238cd
# ╠═ed8cb5b0-5350-47e4-8f63-d8fff0c1c5dc
# ╠═9ce162c8-d19f-4f2b-8b66-dfd0fc6a1351
# ╠═bf65c69e-8c6e-4fd1-a1ef-839d59979fce
# ╠═df410b44-8f53-42f7-9c78-650b55629e83
# ╠═c8f82b71-eb1c-4c25-90df-8bf3bee488e9
# ╠═16d31c4f-07ab-4cd7-8023-94738d89b51d
# ╠═7f26f432-c370-4025-b549-fbfe38ed9392
# ╠═f26428a8-6fae-466b-b1bc-85eac8d2f257
# ╠═01e401bf-4193-4fe6-bbdc-40d731bac48b
# ╟─47d5d34a-d02b-4302-b88c-cb5f15f770cc
# ╟─77ff62b7-5357-49f9-abab-a988e02c5490
# ╟─0b681b0f-8850-4411-b59e-3af30a50529a
# ╠═01830f7c-fdda-44fe-80b9-ca6b60fbba26
# ╠═eeda03e9-af80-41ca-93e1-1eb4db66c848
# ╟─434791e8-5cfe-4c1e-9598-9cfd183ff151
# ╟─86853fb1-5ae3-459d-925f-9b0eed8b1e7b
# ╠═2a4caefd-9ad8-4726-82d6-e4ef2430ef63
# ╠═0c4393a9-72b6-4818-be0b-4d292d8f9c9c
# ╠═58730588-24d4-4dd9-bec1-e8a708595dd8
# ╠═641cc4bc-3a9a-4636-b1c2-4f984f823c87
# ╠═070c46d0-6934-4e1f-a4f9-f93a41cdc7e4
# ╠═98ac2495-26e7-4ab0-9524-052f7f27f47f
# ╟─e46e90c5-7ada-4906-bdcb-b7cae4fbde6d
# ╠═0c10bec7-d980-42db-957d-302ec7d6ab63
# ╠═8bf6a8bd-7a78-489b-b499-3ac900e62fe0
# ╠═10a5b6c8-525c-4d8c-aed7-78187737dee0
# ╠═614e9d48-efd6-41fc-87cf-fc2a825cb451
# ╠═e3220e05-a8d7-4f54-aa5b-9bc3cfc9c370
# ╠═9d93ce94-557a-43d6-a4e7-e4d51bc5cc49
# ╠═e951398a-6b4c-425c-a8ad-6ae9403c9448
