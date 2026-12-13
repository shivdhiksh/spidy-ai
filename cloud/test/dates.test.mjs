import test from 'node:test';
import assert from 'node:assert/strict';
import {dateRange} from '../src/lookups.mjs';
test('December 18 uses the complete Indian calendar day',()=>{
  const range=dateRange('on 18th December?',new Date('2026-12-01T09:00:00Z'));
  assert.equal(range.start,'2026-12-17T18:30:00.000Z');assert.equal(range.end,'2026-12-18T18:30:00.000Z');
});
test('relative days use Indian time at UTC year boundaries',()=>{
  const range=dateRange('tomorrow',new Date('2026-12-31T20:00:00Z'));
  assert.equal(range.start,'2027-01-01T18:30:00.000Z');assert.match(range.label,/2 January 2027/);
});
test('invalid dates are rejected rather than rolled into another month',()=>{
  assert.throws(()=>dateRange('31 February 2026'),/not valid/);
});
test('whole months and week ranges use calendar boundaries rather than rolling days',()=>{
  const current=new Date('2026-12-02T08:00:00Z');
  const month=dateRange('show December events',current);
  assert.equal(month.start,'2026-11-30T18:30:00.000Z');assert.equal(month.end,'2026-12-31T18:30:00.000Z');
  const nextMonth=dateRange('next month',current);
  assert.equal(nextMonth.start,'2026-12-31T18:30:00.000Z');assert.equal(nextMonth.end,'2027-01-31T18:30:00.000Z');
  const week=dateRange('what is happening next week?',current);
  assert.equal(week.start,'2026-12-06T18:30:00.000Z');assert.equal(week.end,'2026-12-13T18:30:00.000Z');
});
test('weekdays, inclusive date spans and day-after-tomorrow are supported',()=>{
  const current=new Date('2026-12-02T08:00:00Z');
  assert.equal(dateRange('this Friday',current).start,'2026-12-03T18:30:00.000Z');
  const span=dateRange('between 17 and 20 December',current);
  assert.equal(span.start,'2026-12-16T18:30:00.000Z');assert.equal(span.end,'2026-12-20T18:30:00.000Z');
  assert.equal(dateRange('day after tomorrow',current).start,'2026-12-03T18:30:00.000Z');
});
