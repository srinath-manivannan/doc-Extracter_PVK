CREATE DATABASE IF NOT EXISTS docextract
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE docextract;

CREATE TABLE IF NOT EXISTS bills (
  id VARCHAR(36) PRIMARY KEY,
  created_at DATETIME(6) NOT NULL,
  file_name VARCHAR(512) NOT NULL,
  page INT NOT NULL DEFAULT 0,
  purpose VARCHAR(512) NOT NULL,
  doc_type VARCHAR(128) NOT NULL,
  title VARCHAR(512) NOT NULL,
  bill_no VARCHAR(128) NOT NULL,
  bill_date VARCHAR(32) NOT NULL,
  amount DECIMAL(12,2) NOT NULL DEFAULT 0,
  fields JSON NULL,
  INDEX idx_bills_created_at (created_at),
  INDEX idx_bills_page (page),
  INDEX idx_bills_bill_no (bill_no)
) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
