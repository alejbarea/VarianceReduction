
using Random
using Plots  # For plotting

function monte_carlo_simulation(n,t)
    f(x,t) = 1 ./(1 .+ t.*x.^2)
    x = f(randn(n),t)
    return mean(x), var(x)
end

function monte_carlo_variance_reduction(n,t)
    x = randn(n)
    y = 1 .- t .* x.^2
    f(x,t) = 1 ./(1 .+ t.*x.^2)
    beta = cov(f(x,t),y)/var(y)
    ~, aux = monte_carlo_simulation(n,t)
    return mean(f(x,t) - beta .*y) + beta * (1 - t), aux*(1 - (cov(f(x,t),y)^2)/(aux*var(y)))
end


# Sweep t from 0 to 10 in 100 steps and plot variances
n = 100
t_values = range(0, stop=10, length=100)
vars_mc = Float64[]
vars_vr = Float64[]

for t in t_values
    _, var_1 = monte_carlo_simulation(n, t)
    _, var_2 = monte_carlo_variance_reduction(n, t)
    push!(vars_mc, var_1)
    push!(vars_vr, var_2)
end

plot(t_values, vars_mc, label="MC Variance", xlabel="t", ylabel="Variance", legend=:topright, lw=2)
plot!(t_values, vars_vr, label="Variance Reduction", lw=2)
title!("Variance vs t for Monte Carlo and Variance Reduction")
