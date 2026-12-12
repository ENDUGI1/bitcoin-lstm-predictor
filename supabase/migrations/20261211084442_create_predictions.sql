-- One LSTM forecast per 15-minute target close, verified later against the
-- Binance candle close. This table is the model's public track record.
create table public.predictions (
  id               bigint generated always as identity primary key,
  model_version    text             not null,
  target_time      timestamptz      not null,  -- the close being forecast
  created_at       timestamptz      not null default now(),
  base_price       double precision not null check (base_price > 0),
  predicted_close  double precision not null check (predicted_close > 0),
  confidence       double precision check (confidence between 0 and 100),
  data_source      text             not null default 'binance',
  actual_close     double precision check (actual_close > 0),
  verified_at      timestamptz,
  constraint predictions_one_per_target unique (model_version, target_time),
  constraint predictions_outcome_complete check ((actual_close is null) = (verified_at is null))
);

comment on table public.predictions is
  'LSTM track record: one forecast per 15-minute target close, verified against the Binance close.';

create index predictions_pending_idx on public.predictions (target_time) where actual_close is null;
create index predictions_recent_idx  on public.predictions (model_version, target_time desc);

alter table public.predictions enable row level security;

-- The app calls PostgREST server-side with the publishable (anon) key. It may
-- read the record, log new forecasts and fill in each outcome exactly once.
-- It can never delete rows or rewrite a forecast.
revoke all on public.predictions from anon, authenticated;
grant select, insert on public.predictions to anon;
grant update (actual_close, verified_at) on public.predictions to anon;

create policy "track record is readable" on public.predictions
  for select to anon using (true);

create policy "new forecasts start unverified" on public.predictions
  for insert to anon with check (actual_close is null and verified_at is null);

create policy "outcomes are written once" on public.predictions
  for update to anon using (actual_close is null) with check (actual_close is not null);
