"""Tests for the mention_counts plugin. All API replies are mocked."""

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from app.plugins import mention_counts
from app.plugins.mention_counts import Plugin

TODAY = pd.Timestamp(datetime.now(timezone.utc).date())
LAST = TODAY - timedelta(days=2)  # newest day in the reply
DAYS = pd.date_range(end=LAST, periods=7, freq='D')
COUNTS = [10, 11, 12, None, 14, 15, 16]


class Reply:
    def __init__(self, body, status=200):
        self.body = body
        self.status_code = status

    def json(self):
        return self.body


def chart(counts=COUNTS, days=DAYS):
    series = [{'date': d.strftime('%Y-%m-%d'), 'value': v} for d, v in zip(days, counts)]
    return Reply({'success': True, 'data': {'kind': 'mentions', 'series': series}, 'meta': None})


@pytest.fixture
def api(monkeypatch):
    calls = []
    state = {'reply': chart()}

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        return state['reply']

    monkeypatch.setenv('ASSETFEED_API_KEY', 'test-key')
    monkeypatch.setattr(mention_counts.requests, 'get', fake_get)
    state['calls'] = calls
    return state


def bars(start=DAYS[0], end=TODAY, freq='12h'):
    index = pd.date_range(start, end + timedelta(hours=12), freq=freq, name='DATE_TIME')
    price = [1.1 + 0.001 * i for i in range(len(index))]
    return pd.DataFrame({'OPEN': price, 'HIGH': price, 'LOW': price, 'CLOSE': price}, index=index)


def counts_for(data, config=None):
    extra, start, end = Plugin().process_additional_datasets(data, config or {})
    assert (start, end) == (data.index.min(), data.index.max())
    assert list(extra.index) == list(data.index)
    return extra['mention_count']


def test_asks_for_seven_days_of_mentions_with_the_key_from_the_environment(api):
    counts_for(bars())

    url, kwargs = api['calls'][0]
    assert url == 'https://api.assetfeed.com/api/v2/get_chart_data'
    assert kwargs['params'] == {'class': 'forex', 'identifier': 'EUR-USD', 'kind': 'mentions', 'days': 7}
    assert kwargs['headers'] == {'Authorization': 'Bearer test-key'}
    assert kwargs['timeout']


def test_every_bar_gets_the_count_of_the_day_before(api):
    column = counts_for(bars())

    assert list(column[DAYS[1].strftime('%Y-%m-%d')]) == [10, 10]
    assert list(column[(LAST + timedelta(days=1)).strftime('%Y-%m-%d')]) == [16, 16]


def test_days_without_a_count_stay_empty(api):
    column = counts_for(bars())

    assert column[DAYS[0].strftime('%Y-%m-%d')].isna().all()      # before the window
    assert column[DAYS[4].strftime('%Y-%m-%d')].isna().all()      # null in the reply
    assert column[TODAY.strftime('%Y-%m-%d')].isna().all()        # not published yet
    assert (column.dropna() > 0).all()


def test_config_sets_the_asset_and_a_longer_lag(api):
    column = counts_for(bars(), {'mention_class': 'crypto', 'mention_identifier': 'bitcoin',
                                 'mention_lag_days': 2, 'plugin': 'mention_counts'})

    assert api['calls'][0][1]['params']['identifier'] == 'bitcoin'
    assert list(column[DAYS[2].strftime('%Y-%m-%d')]) == [10, 10]


def test_timezone_aware_timestamps_are_read_as_utc(api):
    data = bars()
    data.index = data.index.tz_localize('UTC').tz_convert('Etc/GMT-14')

    column = counts_for(data)

    assert column.iloc[2] == 10


def test_a_lag_below_one_day_is_refused(api):
    with pytest.raises(ValueError, match='mention_lag_days'):
        counts_for(bars(), {'mention_lag_days': 0})
    assert api['calls'] == []


def test_a_missing_key_stops_before_any_request(api, monkeypatch):
    monkeypatch.delenv('ASSETFEED_API_KEY')

    with pytest.raises(ValueError, match='ASSETFEED_API_KEY'):
        counts_for(bars())
    assert api['calls'] == []


def test_a_file_that_does_not_reach_the_window_is_refused(api):
    old = bars(start=pd.Timestamp('2020-01-01'), end=pd.Timestamp('2020-01-05'))

    with pytest.raises(ValueError, match='No rows'):
        counts_for(old)


@pytest.mark.parametrize('status, message', [
    (401, 'Invalid or revoked API key.'),
    (403, 'This key cannot read that many days.'),
    (429, 'This key has no requests left.'),
])
def test_a_refused_request_says_why(api, status, message):
    api['reply'] = Reply({'success': False, 'error': {'code': 'x', 'message': message}}, status=status)

    with pytest.raises(ValueError) as error:
        counts_for(bars())
    assert str(error.value) == f'AssetFeed refused the request (HTTP {status}): {message}'


def test_mention_days_sets_the_window(api):
    counts_for(bars(), {'mention_days': 30})

    assert api['calls'][0][1]['params']['days'] == 30


def test_runs_through_the_cli_pipeline(api, tmp_path, monkeypatch):
    from app.config import DEFAULT_VALUES
    from app.data_processor import run_feature_engineering_pipeline

    monkeypatch.chdir(tmp_path)
    bars().reset_index().to_csv('in.csv', index=False)
    config = dict(DEFAULT_VALUES, input_file='in.csv', output_file='out.csv', save_log=None,
                  plugin='mention_counts', column_roles_migration='LEGACY_ALL_COLUMNS_ARE_FEATURES')

    run_feature_engineering_pipeline(config, Plugin())

    out = pd.read_csv('out.csv')
    assert list(out.columns) == ['DATE_TIME', 'OPEN', 'HIGH', 'LOW', 'CLOSE', 'mention_count']
    assert len(out) == len(bars())
    assert list(out['mention_count'])[:4] == [-1, -1, 10, 10]  # the pipeline writes gaps as -1
