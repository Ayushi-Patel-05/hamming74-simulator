-- Useful queries on the simulator database

-- 1. Recent transmissions with their outcome
SELECT t.transmission_id, m.text, t.error_rate, t.bits_flipped,
       t.raw_bit_errors, t.residual_bit_errors, t.created_at
FROM transmissions t JOIN messages m USING (message_id)
ORDER BY t.transmission_id DESC LIMIT 20;

-- 2. Average raw vs residual bit errors per error rate
SELECT error_rate,
       COUNT(*)                     AS runs,
       AVG(raw_bit_errors)          AS avg_raw_errors,
       AVG(residual_bit_errors)     AS avg_residual_errors
FROM transmissions
GROUP BY error_rate
ORDER BY error_rate;

-- 3. How often does each syndrome (hence each bit position) occur?
SELECT syndrome, error_position, COUNT(*) AS times_seen
FROM error_log
WHERE syndrome <> 0
GROUP BY syndrome, error_position
ORDER BY syndrome;

-- 4. Outcome breakdown across all blocks
SELECT outcome, COUNT(*) AS blocks FROM error_log GROUP BY outcome;

-- 5. Blocks the code could not fix for one transmission (replace 1)
SELECT block_index, flips_in_block, syndrome, error_position, outcome
FROM error_log
WHERE transmission_id = 1 AND outcome <> 'corrected';
