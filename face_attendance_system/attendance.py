"""Attendance record management with Pandas (one CSV per day)."""
from datetime import datetime
from typing import Dict, Optional

import pandas as pd

import config

COLUMNS = ["Name", "Date", "Time", "Distance"]


class AttendanceLogger:
    def __init__(self, cooldown_sec: int = config.ATTENDANCE_COOLDOWN_SEC):
        self.cooldown = cooldown_sec
        self._last_seen: Dict[str, datetime] = {}
        self._marked_today: set = set()
        self._load_today()

    @staticmethod
    def _file_for(date_str: str):
        return config.ATTENDANCE_DIR / f"attendance_{date_str}.csv"

    def _load_today(self) -> None:
        today = datetime.now().strftime("%Y-%m-%d")
        f = self._file_for(today)
        self.df = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=COLUMNS)
        self._marked_today = set(self.df["Name"])

    def mark(self, name: str, distance: float, now: Optional[datetime] = None) -> bool:
        """Log attendance once per person per day. Returns True if newly marked."""
        now = now or datetime.now()
        last = self._last_seen.get(name)
        self._last_seen[name] = now
        if name in self._marked_today:
            return False
        if last and (now - last).total_seconds() < self.cooldown:
            return False
        row = {
            "Name": name,
            "Date": now.strftime("%Y-%m-%d"),
            "Time": now.strftime("%H:%M:%S"),
            "Distance": round(distance, 4),
        }
        self.df = pd.concat([self.df, pd.DataFrame([row])], ignore_index=True)
        self._marked_today.add(name)
        self.df.to_csv(self._file_for(row["Date"]), index=False)
        return True

    @staticmethod
    def monthly_summary(year: int, month: int) -> pd.DataFrame:
        """Days present per person for a given month."""
        frames = [pd.read_csv(f) for f in config.ATTENDANCE_DIR.glob("attendance_*.csv")]
        if not frames:
            return pd.DataFrame(columns=["Name", "DaysPresent"])
        df = pd.concat(frames, ignore_index=True)
        df["Date"] = pd.to_datetime(df["Date"])
        df = df[(df["Date"].dt.year == year) & (df["Date"].dt.month == month)]
        out = df.groupby("Name")["Date"].nunique().rename("DaysPresent").reset_index()
        return out.sort_values("DaysPresent", ascending=False, ignore_index=True)
