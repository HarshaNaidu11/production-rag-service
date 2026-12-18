from sqlalchemy import create_engine, text


def engine_for(url):
    return create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=10)


def rows(connection, statement, **params):
    return connection.execute(text(statement), params).mappings()


def row(connection, statement, **params):
    return rows(connection, statement, **params).first()
