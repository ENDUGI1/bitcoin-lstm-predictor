-- Start the forecast workflow on time: every 15 minutes, and with the daily
-- Telegram brief at 00:03 UTC (07:03 WIB).
--
-- GitHub runs scheduled workflows late or not at all under load: in December
-- 2026 the "*/15" schedule started about six runs a day, so most 15-minute
-- candles got no forecast, 1h/4h forecasts were logged hours into their
-- candle, and the morning brief arrived around noon. pg_cron is exact to the
-- minute and a workflow_dispatch starts within seconds, so the database now
-- starts the job itself. GitHub's schedule (forecast-schedule.yml) stays as a
-- fallback: the job is idempotent, so a candle that gets two runs still keeps
-- one forecast. Only this scheduler sends the brief, so it never doubles.
--
-- The GitHub token never appears in this file. Until a Vault secret named
-- 'github_actions_token' exists (a fine-grained token for this repository
-- with "Actions: read and write"), the job does nothing.

create extension if not exists pg_cron with schema pg_catalog;
create extension if not exists pg_net with schema extensions;

-- Not exposed by the Data API, so the publishable key can't call anything here.
create schema if not exists private;
revoke all on schema private from public, anon, authenticated;

create or replace function private.dispatch_forecast_job(brief boolean default false)
returns bigint                          -- pg_net request id; null when not configured
language plpgsql
set search_path = ''               -- runs as the cron job's owner (postgres), who can read Vault
as $$
declare
  token text;
begin
  select decrypted_secret into token
  from vault.decrypted_secrets
  where name = 'github_actions_token';

  if token is null then
    return null;
  end if;

  return net.http_post(
    url := 'https://api.github.com/repos/ENDUGI1/bitcoin-lstm-predictor/actions/workflows/forecast.yml/dispatches',
    body := jsonb_build_object('ref', 'main', 'inputs', jsonb_build_object('brief', brief::text)),
    headers := jsonb_build_object(
      'Authorization', 'Bearer ' || token,
      'Accept', 'application/vnd.github+json',
      'X-GitHub-Api-Version', '2022-11-28',
      'Content-Type', 'application/json',
      'User-Agent', 'btc-forecaster-scheduler'),
    timeout_milliseconds := 10000
  );
end;
$$;

revoke all on function private.dispatch_forecast_job(boolean) from public, anon, authenticated;

comment on function private.dispatch_forecast_job(boolean) is
  'Starts .github/workflows/forecast.yml through the GitHub API. GitHub answers 204 when the run is queued; '
  'see net._http_response (kept 6 hours).';

-- Scheduling by name replaces an existing job, so this migration can run again.
select cron.schedule('dispatch-forecast-job', '*/15 * * * *',
                     $$select private.dispatch_forecast_job()$$);
select cron.schedule('dispatch-daily-brief', '3 0 * * *',
                     $$select private.dispatch_forecast_job(brief => true)$$);

-- pg_cron never trims its run history; 96 runs a day would pile up.
select cron.schedule('trim-cron-history', '17 4 * * *',
                     $$delete from cron.job_run_details where end_time < now() - interval '7 days'$$);
