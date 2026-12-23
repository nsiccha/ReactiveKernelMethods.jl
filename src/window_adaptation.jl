# Stan's warm-up windows as BlackJAX runs them: a fast initial buffer, slow
# windows that double in length, and a fast terminal buffer. `index` counts the
# warm-up's completed transitions and `stop` is the transition that ends the
# current slow window, zero until the first one has ended. The running
# covariance sees the transitions of slow windows only; after the last window,
# dual averaging can continue for as long as the fit needs it.
# See THIRD_PARTY_NOTICES.md for the BlackJAX reference.
@kernel stan_windows(total, index, stop) = begin
    initial = ifelse(total < 150, div(15 * total, 100), 75)
    terminal = total - ifelse(total < 150, div(total, 10), 50)
    slow = (total >= 20) & (index > initial) & (index <= terminal)
    # Fold a short remainder into the first window, just as at later refits.
    first_stop = ifelse((total >= 150) & (terminal - initial >= 3 * 25), initial + 25, terminal)
    boundary = ifelse(stop == 0, first_stop, stop)
    refit = slow & (index == boundary)

    # The window that ends here held `n` transitions. The next one is twice as
    # long, and takes the rest too if that is shorter than another window.
    next!(n) = begin
        stop = ifelse(6 * n <= terminal - boundary, boundary + 2 * n, terminal)
    end
end
