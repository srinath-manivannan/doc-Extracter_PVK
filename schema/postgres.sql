CREATE TABLE IF NOT EXISTS bills (
  id VARCHAR(36) PRIMARY KEY,
  created_at TIMESTAMP(6) NOT NULL,
  file_name VARCHAR(512) NOT NULL,
  page INTEGER NOT NULL DEFAULT 0,
  purpose VARCHAR(512) NOT NULL,
  doc_type VARCHAR(128) NOT NULL,
  title VARCHAR(512) NOT NULL,
  bill_no VARCHAR(128) NOT NULL,
  bill_date VARCHAR(32) NOT NULL,
  amount NUMERIC(12,2) NOT NULL DEFAULT 0,
  fields JSONB NULL
);

CREATE INDEX IF NOT EXISTS idx_bills_created_at ON bills (created_at);
CREATE INDEX IF NOT EXISTS idx_bills_page ON bills (page);
CREATE INDEX IF NOT EXISTS idx_bills_bill_no ON bills (bill_no);
