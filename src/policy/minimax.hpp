#pragma once
#include "search_types.hpp"
#include "game_history.hpp"

struct MMParams {
    bool use_kp_eval = true;
    bool use_eval_mobility = true;
    bool use_pvs = true;
    bool use_quiescence = true;
    bool use_tt = true;
    bool use_killer_moves = true;
    bool use_history = true;
    bool use_null_move = true;
    bool use_lmr = true;
    int quiescence_max_depth = 8;
    int hash_mb = 128;
    int null_move_r = 2;
    int lmr_full_depth = 3;
    int lmr_move_limit = 4;
    int depth_bonus = 2;
    bool report_partial = true;

    static MMParams from_map(const ParamMap& m){
        MMParams p;
        p.use_kp_eval       = param_bool(m, "UseKPEval", true);
        p.use_eval_mobility = param_bool(m, "UseEvalMobility", true);
        p.use_pvs           = param_bool(m, "UsePVS", true);
        p.use_quiescence    = param_bool(m, "UseQuiescence", true);
        p.use_tt            = param_bool(m, "UseTT", true);
        p.use_killer_moves  = param_bool(m, "UseKillerMoves", true);
        p.use_history       = param_bool(m, "UseHistory", true);
        p.use_null_move     = param_bool(m, "UseNullMove", true);
        p.use_lmr           = param_bool(m, "UseLMR", true);
        p.quiescence_max_depth = param_int(m, "QuiescenceMaxDepth", 8);
        p.hash_mb           = param_int(m, "Hash", 128);
        p.null_move_r       = param_int(m, "NullMoveR", 2);
        p.lmr_full_depth    = param_int(m, "LMRFullDepth", 3);
        p.lmr_move_limit    = param_int(m, "LMRMoveLimit", 4);
        p.depth_bonus       = param_int(m, "DepthBonus", 2);
        p.report_partial    = param_bool(m, "ReportPartial", true);
        return p;
    }
};

class MiniMax{
public:
    static int eval_ctx(
        State *state,
        int depth,
        int alpha,
        int beta,
        GameHistory& history,
        int ply,
        SearchContext& ctx,
        const MMParams& p
    );
    static SearchResult search(
        State *state,
        int depth,
        GameHistory& history,
        SearchContext& ctx
    );

    static ParamMap default_params();
    static std::vector<ParamDef> param_defs();
};
