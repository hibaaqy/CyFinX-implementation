"""SQLAlchemy schema for the 13 operational CyFinX tables.

Ground_Truth is deliberately excluded. It belongs to evaluation and must never
be exposed to the investigation agents.
"""

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    Numeric,
    String,
)
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class Customers(Base):
    __tablename__ = "customers"

    Customer_ID = Column(String(100), primary_key=True)
    Reg_Date = Column(DateTime, nullable=False)
    Acc_Status = Column(String(50), nullable=False)
    City = Column(String(100), nullable=False)
    Customer_segment = Column(String(100), nullable=False)


class AgentRetailers(Base):
    __tablename__ = "Agent_Retailers"

    Agent_ID = Column(String(100), primary_key=True)
    Agent_name = Column(String(255), nullable=False)
    Agent_location = Column(String(255), nullable=False)
    City = Column(String(100), nullable=False)
    Agent_reg_date = Column(DateTime, nullable=False)
    Agent_status = Column(String(50), nullable=False)
    Agent_type = Column(String(50), nullable=False)


class Devices(Base):
    __tablename__ = "Devices"

    Device_ID = Column(String(100), primary_key=True)
    Device_type = Column(String(50), nullable=False)
    Device_OS = Column(String(50), nullable=False)
    Device_model = Column(String(150), nullable=False)
    Device_first_seen = Column(DateTime, nullable=False)
    Device_last_seen = Column(DateTime, nullable=False)
    Device_status = Column(String(50), nullable=False)


class CustomerDevice(Base):
    __tablename__ = "Customer_Device"

    Customer_Device_ID = Column(String(100), primary_key=True)
    Customer_ID = Column(String(100), ForeignKey("customers.Customer_ID"), nullable=False)
    Device_ID = Column(String(100), ForeignKey("Devices.Device_ID"), nullable=False)
    First_seen = Column(DateTime, nullable=False)
    Last_seen = Column(DateTime, nullable=False)
    Link_status = Column(String(50), nullable=False)


class NetworkSessions(Base):
    __tablename__ = "Network_Sessions"

    Session_ID = Column(String(100), primary_key=True)
    Customer_ID = Column(String(100), ForeignKey("customers.Customer_ID"), nullable=False)
    Device_ID = Column(String(100), ForeignKey("Devices.Device_ID"), nullable=False)
    Session_start = Column(DateTime, nullable=False)
    Session_end = Column(DateTime, nullable=False)
    IP_address = Column(String(100), nullable=False)
    Latitude = Column(Float, nullable=True)
    Longitude = Column(Float, nullable=True)
    City = Column(String(100), nullable=False)
    Network_type = Column(String(50), nullable=False)
    ISP = Column(String(100), nullable=True)


class Beneficiaries(Base):
    __tablename__ = "Beneficiaries"

    Beneficiary_ID = Column(String(100), primary_key=True)
    Customer_ID = Column(String(100), ForeignKey("customers.Customer_ID"), nullable=False)
    Beneficiary_customer_ID = Column(String(100), nullable=True)
    Beneficiary_account = Column(String(100), nullable=False)
    Beneficiary_type = Column(String(50), nullable=False)
    Beneficiary_added_time = Column(DateTime, nullable=False)
    Beneficiary_status = Column(String(50), nullable=False)


class Transactions(Base):
    __tablename__ = "Transactions"

    Transaction_ID = Column(String(100), primary_key=True)
    Customer_ID = Column(String(100), ForeignKey("customers.Customer_ID"), nullable=False)
    Session_ID = Column(String(100), ForeignKey("Network_Sessions.Session_ID"), nullable=False)
    Beneficiary_ID = Column(String(100), ForeignKey("Beneficiaries.Beneficiary_ID"), nullable=True)
    Agent_ID = Column(String(100), ForeignKey("Agent_Retailers.Agent_ID"), nullable=True)
    Receiver_ID = Column(String(100), nullable=True)
    Timestamp = Column(DateTime, nullable=False)
    Transaction_Type = Column(String(50), nullable=False)
    Amount = Column(Numeric(18, 2), nullable=False)
    Currency = Column(String(10), nullable=False)
    Channel = Column(String(50), nullable=False)
    Transaction_status = Column(String(50), nullable=False)
    Sender_balance_before = Column(Numeric(18, 2), nullable=False)
    Sender_balance_after = Column(Numeric(18, 2), nullable=False)


class AuthenticationLogs(Base):
    __tablename__ = "Authentication_Logs"

    Auth_event_ID = Column(String(100), primary_key=True)
    Customer_ID = Column(String(100), ForeignKey("customers.Customer_ID"), nullable=False)
    Device_ID = Column(String(100), ForeignKey("Devices.Device_ID"), nullable=False)
    Session_ID = Column(String(100), ForeignKey("Network_Sessions.Session_ID"), nullable=False)
    Event_timestamp = Column(DateTime, nullable=False)
    Event_type = Column(String(100), nullable=False)
    Auth_method = Column(String(50), nullable=False)
    Result = Column(String(50), nullable=False)
    Failure_reason = Column(String(150), nullable=True)
    Attempt_count = Column(Integer, nullable=False)


class BiometricLogs(Base):
    __tablename__ = "Biometric_Logs"

    Biometric_event_ID = Column(String(100), primary_key=True)
    Customer_ID = Column(String(100), ForeignKey("customers.Customer_ID"), nullable=False)
    Transaction_ID = Column(String(100), ForeignKey("Transactions.Transaction_ID"), nullable=False)
    Agent_ID = Column(String(100), ForeignKey("Agent_Retailers.Agent_ID"), nullable=True)
    Event_Timestamp = Column(DateTime, nullable=False)
    Biometric_type = Column(String(50), nullable=False)
    Biometric_required = Column(String(20), nullable=True)
    Attempt_count = Column(Integer, nullable=False)
    Failed_attempts = Column(Integer, nullable=False)
    Result = Column(String(50), nullable=False)


class Complaints(Base):
    __tablename__ = "Complaints"

    Complaint_ID = Column(String(100), primary_key=True)
    Customer_ID = Column(String(100), ForeignKey("customers.Customer_ID"), nullable=False)
    Transaction_ID = Column(String(100), ForeignKey("Transactions.Transaction_ID"), nullable=True)
    Complaint_timestamp = Column(DateTime, nullable=False)
    Complaint_Type = Column(String(100), nullable=False)
    Complaint_channel = Column(String(100), nullable=False)
    Complaint_description = Column(String(1000), nullable=False)
    Complaint_status = Column(String(50), nullable=False)


class FraudAlerts(Base):
    __tablename__ = "Fraud_Alerts"

    Alert_ID = Column(String(100), primary_key=True)
    Customer_ID = Column(String(100), ForeignKey("customers.Customer_ID"), nullable=False)
    Transaction_ID = Column(String(100), ForeignKey("Transactions.Transaction_ID"), nullable=False)
    Alert_timestamp = Column(DateTime, nullable=False)
    Alert_type = Column(String(100), nullable=False)
    Criticality_score = Column(Numeric(8, 4), nullable=False)
    Criticality_level = Column(String(50), nullable=False)
    Alert_source = Column(String(100), nullable=False)
    Alert_status = Column(String(50), nullable=False)


class Cases(Base):
    __tablename__ = "Cases"

    Case_ID = Column(String(100), primary_key=True)
    Customer_ID = Column(String(100), ForeignKey("customers.Customer_ID"), nullable=False)
    Alert_ID = Column(String(100), ForeignKey("Fraud_Alerts.Alert_ID"), nullable=True)
    Complaint_ID = Column(String(100), ForeignKey("Complaints.Complaint_ID"), nullable=True)
    Case_created_timestamp = Column(DateTime, nullable=False)
    Case_source = Column(String(50), nullable=False)
    Case_status = Column(String(50), nullable=False)
    Case_priority = Column(String(50), nullable=False)


class KYCRecords(Base):
    __tablename__ = "KYC_records"

    KYC_ID = Column(String(100), primary_key=True)
    Customer_ID = Column(String(100), ForeignKey("customers.Customer_ID"), nullable=False)
    Full_name = Column(String(255), nullable=False)
    CNIC = Column(String(30), nullable=False)
    DOB = Column(DateTime, nullable=False)
    Guardian_Name = Column(String(255), nullable=False)
    Reg_Mobile = Column(String(30), nullable=False)
    Reg_Address = Column(String(500), nullable=False)
    City = Column(String(100), nullable=False)
    KYC_Reg_Date = Column(DateTime, nullable=False)
    KYC_status = Column(String(50), nullable=False)
    KYC_last_updated_date = Column(DateTime, nullable=False)


__all__ = [
    "Base",
    "Customers",
    "AgentRetailers",
    "Devices",
    "CustomerDevice",
    "NetworkSessions",
    "Beneficiaries",
    "Transactions",
    "AuthenticationLogs",
    "BiometricLogs",
    "Complaints",
    "FraudAlerts",
    "Cases",
    "KYCRecords",
]
