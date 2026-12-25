-- Tiketin is now the only running service in its Render workspace, so it can use
-- the 750 free hours a month alone: around the clock takes at most 744.
-- Go back to '*/10 0-16,23 * * *' before starting another free service there.
select cron.schedule('keep-tiketin-awake', '*/10 * * * *',
                     $$select net.http_get('https://tiketin.onrender.com/', timeout_milliseconds := 10000)$$);
