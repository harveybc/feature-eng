"""
Mention Count Plugin for Feature Engineering.

Adds one column, mention_count: how many posts mentioned an asset on the day
before each row, from the AssetFeed chart API
(https://assetfeed.com/market-data/api?utm_source=github&utm_medium=pr&utm_campaign=integrations&utm_content=feature-eng).

A row on day D gets the count for day D - mention_lag_days, so a bar never
sees posts from its own day. Days are UTC, and row timestamps without a time
zone are read as UTC. The counts arrive late and the newest day can be two
days old: use a lag of 2 if the column must match what was known at the time.

Needs the ASSETFEED_API_KEY environment variable. On the free AssetFeed plan, history covers
7 days.
Older rows have no count (empty here, -1 after app/main.py).
--mention_days asks for 3, 7, 14, 30, 90, 180 or 365 days. The default is 7.

Usage:
    python app/main.py --plugin mention_counts --input_file recent_ohlc.csv \\
        --output_file with_mentions.csv \\
        --column_roles_migration LEGACY_ALL_COLUMNS_ARE_FEATURES

app/main.py transforms the OHLC columns as it does for other plugins. To keep
your CSV values as they are, join the column yourself:

    counts, _, _ = Plugin().process_additional_datasets(data, {})
    data.join(counts)

where data is indexed by DATE_TIME.
"""

import os

import pandas as pd
import requests

API_URL = 'https://api.assetfeed.com/api/v2/get_chart_data'


class Plugin:
    """Joins daily mention counts onto the input rows by date."""

    plugin_params = {
        'mention_class': 'forex',          # crypto, stock, etf, forex or commodity
        'mention_identifier': 'EUR-USD',
        'mention_days': 7,
        'mention_lag_days': 1,
    }

    plugin_debug_vars = ['mention_class', 'mention_identifier', 'mention_days', 'mention_lag_days']

    def __init__(self):
        self.params = self.plugin_params.copy()

    def set_params(self, **kwargs):
        for key, value in kwargs.items():
            if key in self.params:
                self.params[key] = value

    def get_debug_info(self):
        return {var: self.params.get(var) for var in self.plugin_debug_vars}

    def add_debug_info(self, debug_info):
        debug_info.update(self.get_debug_info())

    def process(self, data):
        """The price columns pass through; the counts come from process_additional_datasets()."""
        return data.copy()

    def process_additional_datasets(self, data, config):
        """Return (mention_count per row of data, first timestamp, last timestamp)."""
        self.set_params(**config)
        lag = int(self.params['mention_lag_days'])
        if lag < 1:
            raise ValueError("mention_lag_days must be at least 1, or rows would see their own day")

        counts = self._fetch_counts()
        counts.index = counts.index + pd.Timedelta(days=lag)

        stamps = pd.DatetimeIndex(data.index)
        if stamps.tz is not None:
            stamps = stamps.tz_convert('UTC').tz_localize(None)
        column = pd.DataFrame({'mention_count': counts.reindex(stamps.normalize()).to_numpy()},
                              index=data.index)

        if column['mention_count'].isna().all():
            raise ValueError(
                f"No rows in the input get a mention count: the counts cover rows from "
                f"{counts.index.min():%Y-%m-%d} to {counts.index.max():%Y-%m-%d}, the input runs from "
                f"{stamps.min():%Y-%m-%d} to {stamps.max():%Y-%m-%d}")

        return column, data.index.min(), data.index.max()

    def _fetch_counts(self):
        """Daily counts indexed by date; a day the API reports as null stays NaN."""
        key = os.environ.get('ASSETFEED_API_KEY')
        if not key:
            raise ValueError("Set the ASSETFEED_API_KEY environment variable to use mention_counts")

        response = requests.get(
            API_URL,
            params={
                'class': self.params['mention_class'],
                'identifier': self.params['mention_identifier'],
                'kind': 'mentions',
                'days': int(self.params['mention_days']),
            },
            headers={'Authorization': f'Bearer {key}'},
            timeout=30,
        )
        if response.status_code != 200:
            try:
                reason = response.json()['error']['message']
            except (KeyError, TypeError, ValueError):
                reason = 'no reason given'
            raise ValueError(f"AssetFeed refused the request (HTTP {response.status_code}): {reason}")
        series = response.json()['data']['series']
        if not series:
            raise ValueError(f"No mention counts for {self.params['mention_identifier']}")

        return pd.Series(
            [point['value'] for point in series],
            index=pd.to_datetime([point['date'] for point in series]),
            dtype='float64',
        )
