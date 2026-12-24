------------------------- MODULE TranscriptVerdict -------------------------
(***************************************************************************)
(* evaluate() for the `transcripts` check, which goes red for two reasons: *)
(*   late  no verified transcript archive within transcripts_red_s         *)
(*   gap   sessions on this Mac that no archive holds (session_coverage)   *)
(*                                                                          *)
(* The world: the nightly run may verify an archive or not, logs its row,   *)
(* and replaces the coverage measurement or fails to write one ("none", as  *)
(* it is before a new install's first night). The file may also be lost     *)
(* later. A file that is damaged, failed or too old is read as a gap        *)
(* (session_coverage.read and .judge), so it is the value "gap" here. Each  *)
(* tick may fail to read the receipts or the backup log, and the monitor    *)
(* may skip hours. One night is one step: the few hours in which a first    *)
(* measurement is still running are not a state here.                       *)
(*                                                                          *)
(* All-fixed values: HoldLostGap = TRUE, LostIsRed = TRUE,                  *)
(* GapHasClock = FALSE.                                                     *)
(***************************************************************************)
EXTENDS Integers

CONSTANTS
    Horizon,
    CopyRed,        \* transcripts_red_s (54 h); amber age = red age, so amber is grace or blindness
    Gap,            \* sleep_gap_s (15 min)
    Grace,          \* wake_grace_s (2 h)
    UnknownAmber,   \* unknown_amber_ticks (3)
    HoldLostGap,    \* #2021 round 0b: a lost measurement is UNOBSERVED and the known gap holds;
                    \* FALSE: it was read as "no gap"
    LostIsRed,      \* #2021 round 1: no measurement although a nightly run is logged is red;
                    \* FALSE: it was read as "not measured yet", for ever
    GapHasClock,    \* scratch break when TRUE: the gap's red keeps the copy's clock, so wake grace
                    \* softens it like a late archive
    Focus           \* "transcripts" (replay.py)

None == -1
VARIABLES
    now,
    ver,        \* hour of the newest verified transcript archive, or None
    cov,        \* the measurement on disk: "none" | "clean" | "gap"
    ran,        \* a nightly run that measures coverage has logged its row
    st,         \* the check's state, as a record for replay.py
    clk, unc,   \* persisted: clock, uncovered
    uk, until, resumed, lastTick,
    lastObs,    \* what the last tick read: [rec, cov, due]
    prevSt,     \* st before the last tick
    owed        \* ghost: the last thing any tick READ was a gap, or a due measurement missing
vars == <<now, ver, cov, ran, st, clk, unc, uk, until, resumed, lastTick, lastObs, prevSt, owed>>

Rank(s) == CASE s = "green" -> 0 [] s = "unknown" -> 1 [] s = "amber" -> 2 [] s = "red" -> 3

Init ==
    /\ now = 0 /\ ver = None /\ cov = "none" /\ ran = FALSE
    /\ st = [transcripts |-> "none"] /\ prevSt = "none"
    /\ clk = None /\ unc = FALSE /\ uk = 0
    /\ until = None /\ resumed = None /\ lastTick = None
    /\ lastObs = [rec |-> "unobs", cov |-> "none", due |-> FALSE]
    /\ owed = FALSE

judged == <<st, clk, unc, uk, until, resumed, lastTick, lastObs, prevSt, owed>>

Advance == now < Horizon /\ now' = now + 1 /\ UNCHANGED <<ver, cov, ran, judged>>

(* jsonl_backup.main: _run_nightly, then _write_coverage                    *)
NightlyRun ==
    /\ \E v \in {ver, now}, c \in {"none", "clean", "gap"} :
         /\ ver' = v
         /\ cov' = c
         /\ v # ver \/ c # cov \/ ~ran
    /\ ran' = TRUE
    /\ UNCHANGED <<now, judged>>

LoseMeasurement == cov # "none" /\ cov' = "none" /\ UNCHANGED <<now, ver, ran, judged>>

(* health_verdict._raw_checks "transcripts", then evaluate()                *)
Tick ==
    /\ lastTick < now
    /\ \E rec \in {"seen", "unobs"}, log \in {"seen", "unobs"} :
       LET prior == st.transcripts
           res0 == IF lastTick # None /\ now - lastTick > Gap THEN now ELSE resumed
           res == IF res0 # None /\ now - res0 > Grace THEN None ELSE res0
           \* _verified_age
           clock == IF rec = "seen" THEN ver ELSE clk
           aged == IF clock = None THEN (IF rec = "seen" THEN "red" ELSE "unknown")
                   ELSE IF now - clock > CopyRed THEN "red" ELSE "green"
           \* the coverage overlay
           due == ran /\ log = "seen"
           uncovered == \/ cov = "gap"
                        \/ LostIsRed /\ cov = "none" /\ due
                        \/ (HoldLostGap /\ cov = "none" /\ unc)
           raw == IF uncovered THEN "red" ELSE aged
           rawClock == IF uncovered /\ ~GapHasClock THEN None ELSE clock
           evidence == uncovered \/ rec = "seen"
           \* evaluate(): unknown, hold, wake grace
           uk1 == IF raw = "unknown" THEN uk + 1 ELSE 0
           base == IF prior = "none" THEN "unknown" ELSE prior
           held == IF raw = "unknown"
                   THEN (IF base = "red" THEN "red"
                         ELSE IF uk1 >= UnknownAmber THEN "amber" ELSE base)
                   ELSE IF ~evidence /\ prior \in {"amber", "red"} /\ Rank(raw) < Rank(prior)
                        THEN prior ELSE raw
           sameCopy == rawClock # None /\ rawClock = clk
           d0 == IF raw = "unknown" THEN until
                 ELSE IF ~sameCopy \/ raw = "green" THEN None ELSE until
           crossing == raw # "unknown" /\ held = "red" /\ prior # "red" /\ sameCopy
           expired == rawClock + CopyRed
           d1 == IF crossing /\ d0 = None /\ lastTick # None /\ res # None
                    /\ lastTick <= expired /\ expired < res
                 THEN res + Grace ELSE d0
           final == IF crossing /\ d1 # None /\ now <= d1 THEN "amber" ELSE held
       IN /\ st' = [transcripts |-> final]
          /\ prevSt' = prior
          /\ clk' = clock
          /\ unc' = uncovered
          /\ uk' = IF uk1 > UnknownAmber THEN UnknownAmber ELSE uk1
          /\ until' = d1
          /\ resumed' = res
          /\ lastTick' = now
          /\ lastObs' = [rec |-> rec, cov |-> cov, due |-> due]
          /\ owed' = IF cov = "none" THEN owed \/ (LostIsRed /\ due) ELSE cov = "gap"
    /\ UNCHANGED <<now, ver, cov, ran>>

Next == Advance \/ NightlyRun \/ LoseMeasurement \/ Tick
Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
TypeOK ==
    /\ st.transcripts \in {"none", "green", "amber", "red", "unknown"}
    /\ cov \in {"none", "clean", "gap"}
    /\ clk \in None..Horizon /\ until \in None..(Horizon + Grace)

(* A gap a tick reads is red on that tick. Waking up never excuses it.      *)
GapIsRed == lastObs.cov = "gap" => st.transcripts = "red"

(* "Not measured yet" is over once a nightly run has logged its row: from   *)
(* then on a missing measurement is red on the tick that sees both.         *)
MissingIsRed == lastObs.cov = "none" /\ lastObs.due => st.transcripts = "red"

(* Section 3d: red leaves only on evidence. The receipts were read, and the *)
(* last measurement anyone read has no gap.                                 *)
RedHoldsUntilEvidence ==
    prevSt = "red" /\ st.transcripts # "red" => lastObs.rec = "seen" /\ ~owed

(* A tick that read the receipts and is not red has a verified archive      *)
(* within the red age, or is inside the one wake-grace window.              *)
NoFalseGreen ==
    lastObs.rec = "seen" /\ st.transcripts # "red" =>
        /\ clk # None
        /\ lastTick - clk <= CopyRed \/ (until # None /\ lastTick <= until)
=============================================================================
