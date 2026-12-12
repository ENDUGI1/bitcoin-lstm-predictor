-- Probabilistic forecasters log a probability of an up close and the 80%
-- range they expect the close to land in, so both can be scored live.
alter table public.predictions
  add column p_up       double precision check (p_up between 0 and 1),
  add column range_low  double precision check (range_low > 0),
  add column range_high double precision check (range_high > 0),
  add constraint predictions_range_complete
    check ((range_low is null) = (range_high is null) and (range_low is null or range_low <= range_high));
