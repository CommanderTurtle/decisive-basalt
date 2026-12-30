// Flash-Next's native decision waves over the slot's resident target prefix.
#include "session.hpp"

namespace basalt::models::qwen4exp::serve {

basalt::model::Result Session::decision_wave(std::vector<basalt::core::ScoreBranch>& branches, int64_t prefix,
                                                uint64_t floor, uint64_t& bytes, const std::function<bool()>& stopped) {
    using basalt::model::Status;
    std::string err;
    if (!e_.commit_settle(err) || !e_.ver.wait_commit(err)) return {Status::Error, err};
    e_.solo_err_.clear();
    if (!e_.solo() && !e_.solo_enter(b_, prefix)) {
        if (!e_.solo_err_.empty()) return {Status::Error, e_.solo_err_};
        return {Status::NotImplemented, {}};
    }
    if (!decision_branches()) return {Status::NotImplemented, {}};
    if (!prefix) {
        if (const auto result = e_.zero_slot(b_); !result.ok()) return result;
        if (e_.solo_bound_ && e_.solo_bound_ != &e_.ss) e_.make_view(*e_.solo_bound_, b_);
    }
    e_.ver.set_solo_rope_offset(e_.vis_rope_offset(b_));
    e_.drive.d.failed = false;
    const bool ok = e_.ver.score_branches(branches, prefix, e_.win_pool_fn, e_.win_pool_user, bytes, floor, err, stopped,
                                          [&](std::string& why) { return e_.round_begin(1, why); });
    if (e_.drive.d.failed) return {Status::Error, e_.drive.d.fail ? e_.drive.d.fail : "expert dispatch failed"};
    if (!ok) return {err.empty() ? Status::NotImplemented : Status::Error, err};
    return {};
}

}  // namespace basalt::models::qwen4exp::serve
