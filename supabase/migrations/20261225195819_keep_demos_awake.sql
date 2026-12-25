-- Keep the two public demos awake on their free hosts.
--
--   BTC Forecaster  Streamlit Cloud sleeps after 12 hours without a visitor.
--                   Every 6 hours, start keep-awake.yml, which opens the
--                   dashboard in a browser.
--   Tiketin         Render sleeps after 15 minutes without a request. Request
--                   it every 10 minutes from 06:00 to midnight WIB (23:00 to
--                   17:00 UTC). Not at night: Render gives a workspace 750 free
--                   hours a month for all its services together, and running
--                   around the clock would take 744 of them.
--
-- The cost here is about 110 small requests a day. The forecast job keeps its
-- own dispatch function, so nothing in this file can affect it.

-- Starts a workflow without inputs. Null until the Vault secret
-- 'github_actions_token' exists (see dispatch_forecast_job).
create or replace function private.dispatch_workflow(workflow text)
returns bigint
language plpgsql
set search_path = ''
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
    url := 'https://api.github.com/repos/ENDUGI1/bitcoin-lstm-predictor/actions/workflows/' || workflow || '/dispatches',
    body := jsonb_build_object('ref', 'main'),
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

revoke all on function private.dispatch_workflow(text) from public, anon, authenticated;

comment on function private.dispatch_workflow(text) is
  'Starts a workflow of the bitcoin-lstm-predictor repository by file name. See net._http_response for the answer.';

select cron.schedule('keep-btc-forecaster-awake', '41 */6 * * *',
                     $$select private.dispatch_workflow('keep-awake.yml')$$);
select cron.schedule('keep-tiketin-awake', '*/10 0-16,23 * * *',
                     $$select net.http_get('https://tiketin.onrender.com/', timeout_milliseconds := 10000)$$);
