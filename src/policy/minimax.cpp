#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

#include "state.hpp"
#include "minimax.hpp"

namespace {

struct ScoredMove {
    Move move;
    int score;
};

enum TTFlag {
    TT_EXACT = 0,
    TT_LOWER = 1,
    TT_UPPER = 2,
};

struct TTEntry {
    uint64_t key = 0;
    int depth = -1;
    int score = 0;
    int flag = TT_EXACT;
    Move best_move = Move();
    bool has_best = false;
};

static std::unordered_map<uint64_t, TTEntry> tt;
static size_t tt_max_entries = 1 << 20;
static Move killer_moves[64][2];
static int history_score[2][BOARD_H][BOARD_W][BOARD_H][BOARD_W] = {};

static bool same_move(const Move& a, const Move& b){
    return a == b;
}

static size_t hash_mb_to_entries(int hash_mb){
    if(hash_mb < 1){
        hash_mb = 1;
    }
    size_t bytes = (size_t)hash_mb * 1024ULL * 1024ULL;
    size_t approx_entry_bytes = sizeof(TTEntry) + 32;
    return std::max<size_t>(1024, bytes / approx_entry_bytes);
}

static void configure_tt(const MMParams& p){
    tt_max_entries = hash_mb_to_entries(p.hash_mb);
    if(tt.size() > tt_max_entries){
        tt.clear();
    }
}

static void clear_search_heuristics(){
    for(int ply = 0; ply < 64; ply++){
        killer_moves[ply][0] = Move();
        killer_moves[ply][1] = Move();
    }
    std::fill(&history_score[0][0][0][0][0],
              &history_score[0][0][0][0][0] + 2 * BOARD_H * BOARD_W * BOARD_H * BOARD_W,
              0);
}

static bool is_valid_board_move(State* state, const Move& move){
    int fr = (int)move.first.first;
    int fc = (int)move.first.second;
    int tr = (int)move.second.first;
    int tc = (int)move.second.second;
    return fr >= 0 && fr < state->board_h()
        && fc >= 0 && fc < state->board_w()
        && tr >= 0 && tr < state->board_h()
        && tc >= 0 && tc < state->board_w();
}

static bool is_capture(State* state, const Move& move){
    int opp = 1 - state->player;
    int tr = (int)move.second.first;
    int tc = (int)move.second.second;
    if(tr < 0 || tr >= state->board_h() || tc < 0 || tc >= state->board_w()){
        return false;
    }
    return state->piece_at(opp, tr, tc) != 0;
}

static int move_order_score(
    State* state,
    const Move& move,
    int ply,
    const TTEntry* tt_entry,
    const MMParams& p
){
    int self = state->player;
    int opp = 1 - self;
    int fr = (int)move.first.first;
    int fc = (int)move.first.second;
    int tr = (int)move.second.first;
    int tc = (int)move.second.second;

    int attacker = state->piece_at(self, fr, fc);
    int victim = 0;
    if(tr >= 0 && tr < state->board_h() && tc >= 0 && tc < state->board_w()){
        victim = state->piece_at(opp, tr, tc);
    }

    int score = 0;
    if(tt_entry && tt_entry->has_best && same_move(move, tt_entry->best_move)){
        score += 2000000;
    }
    if(victim){
        score += PIECE_VALUES[victim] * 100 - PIECE_VALUES[attacker];
        if(victim == 6){
            score += 1000000;
        }
    }else if(ply >= 0 && ply < 64){
        if(p.use_killer_moves && same_move(move, killer_moves[ply][0])){
            score += 900000;
        }else if(p.use_killer_moves && same_move(move, killer_moves[ply][1])){
            score += 800000;
        }
        if(p.use_history && is_valid_board_move(state, move)){
            score += history_score[self][fr][fc][tr][tc];
        }
    }
    if(attacker == 1 && (tr == 0 || tr == state->board_h() - 1)){
        score += PIECE_VALUES[5] - PIECE_VALUES[1];
    }

    int center_r = state->board_h() / 2;
    int center_c = state->board_w() / 2;
    score -= std::abs(tr - center_r) + std::abs(tc - center_c);
    return score;
}

static void remember_killer(int ply, const Move& move){
    if(ply < 0 || ply >= 64){
        return;
    }
    if(same_move(killer_moves[ply][0], move)){
        return;
    }
    killer_moves[ply][1] = killer_moves[ply][0];
    killer_moves[ply][0] = move;
}

static void remember_history(State* state, const Move& move, int depth){
    if(!is_valid_board_move(state, move)){
        return;
    }
    int self = state->player;
    int fr = (int)move.first.first;
    int fc = (int)move.first.second;
    int tr = (int)move.second.first;
    int tc = (int)move.second.second;
    history_score[self][fr][fc][tr][tc] += depth * depth;
}

static std::vector<Move> ordered_moves(
    State* state,
    bool captures_only = false,
    int ply = 0,
    const TTEntry* tt_entry = nullptr,
    const MMParams* p = nullptr
){
    std::vector<ScoredMove> scored;
    scored.reserve(state->legal_actions.size());

    for(const auto& move : state->legal_actions){
        if(captures_only && !is_capture(state, move)){
            continue;
        }
        MMParams defaults;
        const MMParams& params = p ? *p : defaults;
        scored.push_back({move, move_order_score(state, move, ply, tt_entry, params)});
    }

    std::sort(scored.begin(), scored.end(), [](const ScoredMove& a, const ScoredMove& b){
        return a.score > b.score;
    });

    std::vector<Move> result;
    result.reserve(scored.size());
    for(const auto& item : scored){
        result.push_back(item.move);
    }
    return result;
}

static const TTEntry* probe_tt(uint64_t key){
    auto it = tt.find(key);
    if(it == tt.end() || it->second.key != key){
        return nullptr;
    }
    return &it->second;
}

static bool tt_lookup(uint64_t key, int depth, int alpha, int beta, int& out_score){
    const TTEntry* entry = probe_tt(key);
    if(!entry || entry->depth < depth){
        return false;
    }
    if(entry->flag == TT_EXACT){
        out_score = entry->score;
        return true;
    }
    if(entry->flag == TT_LOWER && entry->score >= beta){
        out_score = entry->score;
        return true;
    }
    if(entry->flag == TT_UPPER && entry->score <= alpha){
        out_score = entry->score;
        return true;
    }
    return false;
}

static void tt_store(uint64_t key, int depth, int score, int flag, const Move& best_move, bool has_best){
    if(tt.size() > tt_max_entries){
        tt.clear();
    }
    auto it = tt.find(key);
    if(it != tt.end() && it->second.depth > depth){
        return;
    }
    tt[key] = TTEntry{key, depth, score, flag, best_move, has_best};
}

static int quiescence(
    State* state,
    int alpha,
    int beta,
    GameHistory& history,
    int ply,
    int qdepth,
    SearchContext& ctx,
    const MMParams& p
);

static int search_child(
    State* child,
    int depth,
    int alpha,
    int beta,
    GameHistory& history,
    int ply,
    SearchContext& ctx,
    const MMParams& p,
    bool same_player
){
    if(same_player){
        return MiniMax::eval_ctx(child, depth, alpha, beta, history, ply, ctx, p);
    }
    int raw = MiniMax::eval_ctx(child, depth, -beta, -alpha, history, ply, ctx, p);
    return -raw;
}

static int quiescence(
    State* state,
    int alpha,
    int beta,
    GameHistory& history,
    int ply,
    int qdepth,
    SearchContext& ctx,
    const MMParams& p
){
    ctx.nodes++;
    if(ply > ctx.seldepth){
        ctx.seldepth = ply;
    }
    if(ctx.stop){
        return 0;
    }

    if(state->legal_actions.empty() && state->game_state == UNKNOWN){
        state->get_legal_actions();
    }
    if(state->game_state == WIN){
        return P_MAX - ply;
    }
    if(state->game_state == DRAW){
        return 0;
    }

    int rep_score;
    if(state->check_repetition(history, rep_score)){
        return rep_score;
    }

    uint64_t h = state->hash();
    history.push(h);

    int stand_pat = state->evaluate(p.use_kp_eval, p.use_eval_mobility, &history);
    if(stand_pat >= beta){
        history.pop(h);
        return beta;
    }
    if(stand_pat > alpha){
        alpha = stand_pat;
    }
    if(qdepth <= 0){
        history.pop(h);
        return alpha;
    }

    auto captures = ordered_moves(state, true, ply, nullptr, &p);
    for(const auto& action : captures){
        State* next = state->next_state(action);
        next->get_legal_actions();

        bool same = next->same_player_as_parent();
        int score;
        if(same){
            score = quiescence(next, alpha, beta, history, ply + 1, qdepth - 1, ctx, p);
        }else{
            score = -quiescence(next, -beta, -alpha, history, ply + 1, qdepth - 1, ctx, p);
        }

        delete next;

        if(score >= beta){
            history.pop(h);
            return beta;
        }
        if(score > alpha){
            alpha = score;
        }
    }

    history.pop(h);
    return alpha;
}

} // namespace

int MiniMax::eval_ctx(
    State *state,
    int depth,
    int alpha,
    int beta,
    GameHistory& history,
    int ply,
    SearchContext& ctx,
    const MMParams& p
){
    ctx.nodes++;
    if(ply > ctx.seldepth){
        ctx.seldepth = ply;
    }
    if(ctx.stop){
        return 0;
    }

    if(state->legal_actions.empty() && state->game_state == UNKNOWN){
        state->get_legal_actions();
    }
    if(state->game_state == WIN){
        return P_MAX - ply;
    }
    if(state->game_state == DRAW){
        return 0;
    }

    int rep_score;
    if(state->check_repetition(history, rep_score)){
        return rep_score;
    }

    uint64_t h = state->hash();
    int tt_score = 0;
    if(p.use_tt && tt_lookup(h, depth, alpha, beta, tt_score)){
        return tt_score;
    }

    if(depth <= 0){
        if(p.use_quiescence){
            return quiescence(
                state,
                alpha,
                beta,
                history,
                ply,
                p.quiescence_max_depth,
                ctx,
                p
            );
        }
        return state->evaluate(p.use_kp_eval, p.use_eval_mobility, &history);
    }

    history.push(h);

    if(p.use_null_move && depth >= p.null_move_r + 2 && beta < P_MAX - 100){
        State* null_state = static_cast<State*>(state->create_null_state());
        if(null_state){
            int reduced_depth = depth - p.null_move_r - 1;
            int null_score = -eval_ctx(
                null_state,
                reduced_depth,
                -beta,
                -beta + 1,
                history,
                ply + 1,
                ctx,
                p
            );
            delete null_state;
            if(null_score >= beta){
                history.pop(h);
                if(p.use_tt){
                    tt_store(h, depth, null_score, TT_LOWER, Move(), false);
                }
                return null_score;
            }
        }
    }

    int alpha_orig = alpha;
    int best_score = M_MAX;
    Move best_move = Move();
    bool has_best = false;
    bool first = true;
    int move_number = 0;
    const TTEntry* tt_entry = p.use_tt ? probe_tt(h) : nullptr;
    auto moves = ordered_moves(state, false, ply, tt_entry, &p);

    for(auto& action : moves){
        State* next = state->next_state(action);
        next->get_legal_actions();

        bool same = next->same_player_as_parent();
        bool capture = is_capture(state, action);
        int child_depth = depth - 1;
        int score;
        bool reduce_late_move = p.use_lmr
            && !first
            && !capture
            && depth >= p.lmr_full_depth
            && move_number >= p.lmr_move_limit;

        if(reduce_late_move){
            score = search_child(next, child_depth - 1, alpha, alpha + 1, history, ply + 1, ctx, p, same);
            if(score > alpha){
                score = search_child(next, child_depth, alpha, beta, history, ply + 1, ctx, p, same);
            }
        }else if(first || !p.use_pvs){
            score = search_child(next, child_depth, alpha, beta, history, ply + 1, ctx, p, same);
        }else{
            score = search_child(next, child_depth, alpha, alpha + 1, history, ply + 1, ctx, p, same);
            if(score > alpha && score < beta){
                score = search_child(next, child_depth, alpha, beta, history, ply + 1, ctx, p, same);
            }
        }
        first = false;
        move_number++;

        delete next;

        if(score > best_score){
            best_score = score;
            best_move = action;
            has_best = true;
        }
        if(score > alpha){
            alpha = score;
        }
        if(alpha >= beta){
            if(!is_capture(state, action)){
                remember_killer(ply, action);
                remember_history(state, action, depth);
            }
            break;
        }
    }

    history.pop(h);
    if(p.use_tt && has_best){
        int flag = TT_EXACT;
        if(best_score <= alpha_orig){
            flag = TT_UPPER;
        }else if(best_score >= beta){
            flag = TT_LOWER;
        }
        tt_store(h, depth, best_score, flag, best_move, true);
    }
    return best_score;
}

SearchResult MiniMax::search(
    State *state,
    int depth,
    GameHistory& history,
    SearchContext& ctx
){
    ctx.reset();
    MMParams p = MMParams::from_map(ctx.params);
    configure_tt(p);
    clear_search_heuristics();
    SearchResult result;
    int search_depth = std::max(0, depth + p.depth_bonus);
    result.depth = search_depth;

    if(!state->legal_actions.size()){
        state->get_legal_actions();
    }

    int best_score = M_MAX;
    int alpha = M_MAX;
    int move_index = 0;
    int total_moves = (int)state->legal_actions.size();
    const TTEntry* tt_entry = p.use_tt ? probe_tt(state->hash()) : nullptr;
    auto moves = ordered_moves(state, false, 0, tt_entry, &p);

    for(auto& action : moves){
        State* next = state->next_state(action);
        next->get_legal_actions();

        bool same = next->same_player_as_parent();
        int score = search_child(next, search_depth - 1, alpha, P_MAX, history, 1, ctx, p, same);
        delete next;

        if(score > best_score){
            best_score = score;
            alpha = best_score;
            result.best_move = action;
            result.score = best_score;
            result.pv = {action};
            if(p.use_tt){
                tt_store(state->hash(), search_depth, best_score, TT_EXACT, action, true);
            }

            if(p.report_partial && ctx.on_root_update){
                ctx.on_root_update({result.best_move, best_score, search_depth, move_index + 1, total_moves});
            }
        }
        move_index++;
    }

    result.seldepth = ctx.seldepth;
    result.nodes = ctx.nodes;
    if(result.pv.empty() && !state->legal_actions.empty()){
        result.best_move = state->legal_actions[0];
        result.pv = {result.best_move};
    }
    if(state->legal_actions.empty()){
        result.best_move = Move();
        result.score = 0;
    }

    return result;
}

ParamMap MiniMax::default_params(){
    return {
        {"UseKPEval", "true"},
        {"UseEvalMobility", "true"},
        {"UsePVS", "true"},
        {"UseQuiescence", "true"},
        {"UseTT", "true"},
        {"UseKillerMoves", "true"},
        {"UseHistory", "true"},
        {"UseNullMove", "true"},
        {"UseLMR", "true"},
        {"QuiescenceMaxDepth", "8"},
        {"Hash", "128"},
        {"NullMoveR", "2"},
        {"LMRFullDepth", "3"},
        {"LMRMoveLimit", "4"},
        {"DepthBonus", "2"},
        {"ReportPartial", "true"},
    };
}

std::vector<ParamDef> MiniMax::param_defs(){
    return {
        {"UseKPEval", ParamDef::CHECK, "true"},
        {"UseEvalMobility", ParamDef::CHECK, "true"},
        {"UsePVS", ParamDef::CHECK, "true"},
        {"UseQuiescence", ParamDef::CHECK, "true"},
        {"UseTT", ParamDef::CHECK, "true"},
        {"UseKillerMoves", ParamDef::CHECK, "true"},
        {"UseHistory", ParamDef::CHECK, "true"},
        {"UseNullMove", ParamDef::CHECK, "true"},
        {"UseLMR", ParamDef::CHECK, "true"},
        {"QuiescenceMaxDepth", ParamDef::SPIN, "8", 0, 16},
        {"Hash", ParamDef::SPIN, "128", 16, 1024},
        {"NullMoveR", ParamDef::SPIN, "2", 1, 4},
        {"LMRFullDepth", ParamDef::SPIN, "3", 2, 8},
        {"LMRMoveLimit", ParamDef::SPIN, "4", 2, 16},
        {"DepthBonus", ParamDef::SPIN, "2", 0, 6},
        {"ReportPartial", ParamDef::CHECK, "true"},
    };
}
