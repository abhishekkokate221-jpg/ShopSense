-- ShopSense Oracle Connection Verification

SELECT USER AS connected_user
FROM DUAL;

SELECT
    SYS_CONTEXT('USERENV', 'CON_NAME') AS container_name,
    SYS_CONTEXT('USERENV', 'SERVICE_NAME') AS service_name
FROM DUAL;

SELECT
    USERNAME,
    ACCOUNT_STATUS
FROM USER_USERS;
