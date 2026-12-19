// src/program/serve/request.cpp - ordered execution of one request.
#include "request.hpp"

namespace basalt::program::serve {

Flow Request::execute() {
    if (basalt::core::diagnostics().decode_timing) first_token_timing.emplace(Clock::now());
    struct Scope {   // what tells the idle conversations' parking where this request works, until it ends
        Runtime& r;
        ~Scope() {
            if (r.jev_scoring) {
                r.decision_read(false);
                if (r.jev_cache.armed) r.jev_cache.touch();
            }
            r.solo_out = nullptr; r.solo_busy = false; r.park_keep = -1; r.jev_scoring = false;
        }
    } scope{runtime_};
    auto finish_request = [&](Flow flow) -> Flow {
        if (flow == Flow::next) {
            runtime_.admit_slot = -1;
            if (!leave_in_slot()) {
                std::printf("ERR %s\n", runtime_.err.c_str());
                std::fflush(stdout);
                return Flow::error;
            }
            runtime_.release_unheld_slots();   // what the request's slot no longer keeps goes back to the KV pool
            std::fflush(stdout);
        } else if (flow == Flow::error) {
            std::fflush(stdout);
        }
        return flow;
    };
    if (const Flow flow = parse(); flow != Flow::proceed) return finish_request(flow);
    runtime_.jev_scoring = spotlight.layers || !score_ids.empty();
    if (!runtime_.expire_jev(runtime_.err, !runtime_.jev_scoring)) {
        std::printf("ERR %s\n", runtime_.err.c_str()); return finish_request(Flow::error);
    }
    if (const Flow flow = prepare_prompt(); flow != Flow::proceed) return finish_request(flow);
    if (const Flow flow = restore(); flow != Flow::proceed) return finish_request(flow);
    if (runtime_.jev_scoring) { runtime_.decision_read(true); runtime_.jev_cache.touch(); }
    if (const Flow flow = read_prompt(); flow != Flow::proceed) return finish_request(flow);
    if (const Flow flow = runtime_.jev_scoring ? score() : decode(); flow != Flow::proceed) return finish_request(flow);
    return finish_request(complete());
}

}  // namespace basalt::program::serve
